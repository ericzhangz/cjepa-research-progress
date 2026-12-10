"""Reconstruct the matched one-step FourRoom contrast from the committed first batch."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.fourroom_activity_tree_data import SPLIT, save_pt
from general_jepa.full_activity_adjoint import activity_component_gradients
from general_jepa.train_fourroom_full_activity import (
    CLIP_NORM, DEFAULT_OUTPUT, EARLY, GROUNDING_WEIGHT, PHYSICAL, REPEATS,
    copy_parameters, episode_path, json_event, make_model, model_parameters, read_episode, round_directory,
)
from general_jepa.train_standard_ant_activity import write_json


def dot(left, right):
    if left.keys() != right.keys():
        raise ValueError("Gradient vectors have different parameter names")
    return sum(float((left[name].double() * right[name].double()).sum()) for name in left)


def norm(vector):
    return math.sqrt(dot(vector, vector))


def alignment(left, right):
    product = dot(left, right)
    norms = norm(left) * norm(right)
    return dict(dot=product, cosine=product / norms if norms else None)


def snapshots(named):
    return {name: parameter.detach().cpu().clone() for name, parameter in named.items()}


def first_moment_gradient(packet, named):
    """Invert the unclipped first AdamW momentum write, up to moment rounding."""
    if (packet["condition"], packet["round"], packet["update"]["committed_updates"]) != (EARLY, 1, 1):
        raise ValueError("Expected the committed first update of the matched complete model")
    preclip = packet["update"]["gradient_preclip_l2"]
    if not (math.isfinite(preclip) and 0 <= preclip < CLIP_NORM - 1e-6):
        raise ValueError("The exact recorded clip coefficient must be one for this reconstruction")
    state = packet["optimizer"]
    groups = state["param_groups"]
    if len(groups) != 1 or groups[0]["maximize"] or groups[0]["amsgrad"]:
        raise ValueError("Expected the single minimizing AdamW group for the original run")
    if list(packet["parameters"]) != list(named) or len(groups[0]["params"]) != len(named):
        raise ValueError("Current named parameter order differs from the original optimizer order")
    beta1 = groups[0]["betas"][0]
    if not 0 <= beta1 < 1:
        raise ValueError("Invalid archived AdamW first moment coefficient")
    moments = {}
    for (name, parameter), key in zip(named.items(), groups[0]["params"], strict=True):
        entry = state["state"][key]
        value = entry["exp_avg"]
        if (entry["step"].item() != 1 or value.shape != parameter.shape or value.dtype != parameter.dtype
                or not bool(value.isfinite().all())):
            raise ValueError(f"Invalid first AdamW state for {name}")
        moments[name] = value / (1 - beta1)
    return moments


def one_step(model, named, initial, optimizer_record, gradients):
    copy_parameters(model, initial)
    optimizer = torch.optim.AdamW(named.values(), lr=optimizer_record["param_groups"][0]["lr"])
    optimizer.load_state_dict(dict(state={}, param_groups=optimizer_record["param_groups"]))
    for name, parameter in named.items():
        parameter.grad = gradients[name].to(parameter.device).clone()
    preclip = float(torch.nn.utils.clip_grad_norm_(named.values(), CLIP_NORM, error_if_nonfinite=True))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return dict(parameters=snapshots(named), optimizer=optimizer.state_dict(), gradient_preclip_l2=preclip)


def assert_reported_gradients(metrics, component, activity, grounding, combined):
    checked = dict()
    for prefix, vector in (("activity", activity), ("grounding", grounding), ("combined", combined)):
        key = f"{prefix}_grad_norm"
        measured, recorded = norm(vector), metrics[key]
        if not math.isclose(measured, recorded, rel_tol=2e-4, abs_tol=2e-6):
            raise AssertionError(f"Recovered {key}={measured} differs from recorded {recorded}")
        per_parameter = metrics.get(f"parameter_{prefix}_grad_norm", {})
        for name, expected in per_parameter.items():
            observed = norm({name: vector[name]})
            if not math.isclose(observed, expected, rel_tol=2e-4, abs_tol=2e-6):
                raise AssertionError(f"Recovered {key} at {name}={observed} differs from recorded {expected}")
        checked[prefix] = dict(recovered=measured, recorded=recorded, absolute_error=abs(measured - recorded))
    if component["signed_advantages"] != metrics["signed_advantages"]:
        raise AssertionError("Replayed signed costs differ from the committed full batch")
    if not math.isclose(component["activity_loss"], metrics["activity_loss"], rel_tol=2e-4, abs_tol=2e-6):
        raise AssertionError("Replayed activity surrogate differs from the committed full batch")
    return checked


def validate_replayed_step(named, combined, packet):
    by_parameter = {}
    for name in named:
        observed, expected = combined["parameters"][name], packet["parameters"][name]
        difference = (observed - expected).abs()
        tolerance = 8 * torch.finfo(expected.dtype).eps * expected.abs().clamp_min(1e-3)
        if not (bool(torch.isfinite(observed).all()) and bool((difference <= tolerance).all())):
            raise AssertionError(f"Replayed AdamW parameters differ at {name}, max error={float(difference.max())}")
        by_parameter[name] = dict(max_abs=float(difference.max()), unequal=int(difference.count_nonzero()))
    moment_errors = defaultdict(float)
    expected_state = packet["optimizer"]["state"]
    replay_state = combined["optimizer"]["state"]
    for key, expected in expected_state.items():
        for field in ("exp_avg", "exp_avg_sq", "step"):
            actual = replay_state[key][field].detach().cpu()
            torch.testing.assert_close(actual, expected[field], rtol=8 * torch.finfo(actual.dtype).eps, atol=0,
                                       msg=f"First AdamW {field} does not reproduce optimizer parameter {key}")
            moment_errors[field] = max(moment_errors[field], float((actual - expected[field]).abs().max()))
    return dict(max_abs=max(item["max_abs"] for item in by_parameter.values()),
                unequal=sum(item["unequal"] for item in by_parameter.values()), by_parameter=by_parameter,
                max_absolute_moment_error=dict(moment_errors))


def run(original, output, device):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(.75, device)
    directory = round_directory(original, EARLY, 1)
    packet = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
    update = json.loads((directory / "UPDATE.json").read_text(encoding="utf-8"))
    if update != json.loads(json.dumps(packet["update"])):
        raise ValueError("The committed checkpoint and its UPDATE.json disagree")
    episodes = [read_episode(episode_path(directory, source, repeat), source, repeat, 1)
                for source in SPLIT["fit"] for repeat in range(REPEATS)]
    observed = {str(source): [episode["success"] for episode in episodes if episode["source"] == source]
                for source in SPLIT["fit"]}
    if observed != update["fit_by_source"]:
        raise ValueError("Archived trajectories disagree with the recorded first-batch outcomes")
    model = make_model(EARLY, device)
    named = model_parameters(model)
    initial = snapshots(named)
    combined = first_moment_gradient(packet, named)
    started = time.perf_counter()

    def progress(completed, total, episode):
        json_event(dict(event="activity_only_adjoint", completed=completed, total=total,
                        source=episode["source"], repeat=episode["repeat"], seconds=time.perf_counter() - started))

    with sdpa_kernel(SDPBackend.MATH):
        component = activity_component_gradients(model, episodes, progress_hook=progress)
    activity = component["gradients"]
    weighted_grounding = {name: combined[name] - act for name, act in activity.items()}
    grounding = {name: value / GROUNDING_WEIGHT for name, value in weighted_grounding.items()}
    save_pt(output / "GRADIENT_COMPONENTS.pt", dict(activity=activity, grounding=grounding, combined=combined,
                                                    source_activity=component["source_gradients"],
                                                    activity_loss=component["activity_loss"],
                                                    signed_advantages=component["signed_advantages"]))
    checks = assert_reported_gradients(update["metrics"], component, activity, grounding, combined)
    replay = one_step(model, named, initial, packet["optimizer"], combined)
    parameter_check = validate_replayed_step(named, replay, packet)
    paired = one_step(model, named, initial, packet["optimizer"], weighted_grounding)
    save_pt(output / "INITIAL.pt", dict(condition=EARLY, round=0, parameters=initial,
                                        optimizer=dict(state={}, param_groups=packet["optimizer"]["param_groups"])))
    save_pt(output / "COMBINED_REPLAY.pt", dict(condition=EARLY, round=1, **replay))
    save_pt(output / "PHYSICAL_PAIRED.pt", dict(condition=PHYSICAL, round=1, **paired))
    source = {str(source): dict(norm=norm(vector), activity_loss=component["source_losses"][source],
                                grounding=alignment(vector, grounding), combined=alignment(vector, combined))
              for source, vector in component["source_gradients"].items()}
    difference = {name: paired["parameters"][name] - packet["parameters"][name] for name in named}
    summary = dict(status="matched_full_batch", archived_update=str(directory / "checkpoint.pt"),
                   original_batch=len(episodes), replayed_activity_episodes=component["active_episodes"],
                   omitted_zero_activity_episodes=len(episodes) - component["active_episodes"],
                   activity_loss=component["activity_loss"], observed_checks=checks, first_step_replay=parameter_check,
                   activity_vs_grounding=alignment(activity, grounding),
                   activity_vs_weighted_grounding=alignment(activity, weighted_grounding),
                   optimizer_update_arms_l2_distance=norm(difference),
                   physical_update_preclip_norm=paired["gradient_preclip_l2"],
                   nonzero_source_activity=source, seconds=time.perf_counter() - started,
                   rounding="FP32 first moment inversion and subtractive recovery are numerical. "
                            "Combined replay was checked against every archived parameter and optimizer moment. "
                            "The paired grounding gradient inherits first-moment and replay rounding.",
                   fit_by_source=update["fit_by_source"])
    write_json(output / "FIRST_UPDATE_AUDIT.json", summary)
    json_event(dict(event="matched_first_update_ready", report=str(output / "FIRST_UPDATE_AUDIT.json")))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "first_update_audit")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    run(args.original.resolve(), args.output.resolve(), torch.device(args.device))


if __name__ == "__main__":
    main()
