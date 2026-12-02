"""One frozen old-S by visual-arrival interaction check on original Ant code."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import fields
import json
from pathlib import Path
import time

import h5py
import numpy as np
import psutil
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ant_host import AntVisualSource
from learn_factual import AntHost, BUDGET, FactualPilot, HORIZON, append, load_episode
from tension import ActivityState


HERE = Path(__file__).resolve().parent
GOAL_IDS = tuple(range(10, 42))
EPISODES = (48, 49)
READS = tuple(range(1, 48))


def four_sources(host, current, previous):
    """Only visual fields change; all four cells use current proprioception."""
    old_visual = host.model.encoder.pixel_encoder.projector(previous.cls)
    old_base = host.model.encoder.projector(torch.cat((old_visual, current.proprio), -1))
    old = AntVisualSource(previous.tokens, previous.cls, old_base, previous.patches, current.proprio)
    return AntVisualSource(*(torch.cat([getattr(s, f.name) for s in (current, current, old, old)], 0)
                             for f in fields(AntVisualSource)))


def phase(first, raw):
    if first is None:
        return "never_hit_by_deadline"
    return "before_first_hit" if raw < first else ("first_hit_at_read" if raw == first else "after_first_hit")


def summarize(rows):
    columns = ("old_state_swap_l2", "gain_swap_l2", "cls_interaction_l2", "fused_interaction_l2",
               "fused_interaction_max_abs", "probability_interaction", "abs_probability_interaction",
               "current_probability_correct_minus_swapped", "factual_brier_swapped_minus_correct",
               "factual_mse_swapped_minus_correct", "prediction_endpoint_interaction_l2")
    result = dict(rows=len(rows), source_episodes=len({r["episode"] for r in rows}),
                  distinct_activity_pairs=len({(r["episode"], r["goal_episode"]) for r in rows}))
    if rows:
        result["means"] = {key: float(np.mean([r[key] for r in rows])) for key in columns}
        result["ranges"] = {key: [min(r[key] for r in rows), max(r[key] for r in rows)] for key in columns}
        result["factual_correct_brier"] = float(np.mean([r["factual_brier_correct"] for r in rows]))
        result["factual_swapped_brier"] = float(np.mean([r["factual_brier_swapped"] for r in rows]))
        result["factual_brier_correct_better_rows"] = sum(r["factual_brier_swapped_minus_correct"] > 0 for r in rows)
        result["factual_brier_equal_rows"] = sum(r["factual_brier_swapped_minus_correct"] == 0 for r in rows)
        result["exactly_zero_fused_interaction_rows"] = sum(r["fused_interaction_l2"] == 0 for r in rows)
    return result


@torch.no_grad()
def main():
    protocol = json.loads((HERE/"arrival_interaction_protocol.json").read_text())
    if ((protocol["source_episodes"], protocol["goal_episode_ids_inclusive"], protocol["raw_read_domain"])
            != (list(EPISODES), [10, 41], dict(first=5, last=235, stride=5))):
        raise ValueError("Locked observation panel changed")
    if json.loads((HERE/"extension_verification.json").read_text())["status"] != "verified_fixed_ant_extension":
        raise ValueError("Original source records not verified")
    output = HERE/"arrival_interaction_rows.jsonl"
    if output.exists():
        raise FileExistsError("Preserve the existing locked run; do not overwrite")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1., 4*1024**3/torch.cuda.get_device_properties(0).total_memory))
    start = time.monotonic()
    host = AntHost("cuda")
    host.enable_entry_adapter()
    model = FactualPilot(host).to("cuda").eval()
    trained = torch.load(HERE/protocol["checkpoint"], map_location="cuda", weights_only=True)
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(parameters) != set(trained):
        raise ValueError("Checkpoint does not exactly match the original trainable scope")
    for name, p in parameters.items():
        p.copy_(trained[name])
    model.requires_grad_(False)
    del trained
    historical = {(r["episode"], r["goal_episode"], r["raw"]): r for r in
                  (json.loads(line) for line in (HERE/"extension_learning/factual_rows.jsonl").read_text().splitlines())}
    swapped = torch.arange(len(GOAL_IDS), device="cuda").reshape(-1, 2).flip(1).flatten()
    rows, alignment_errors = [], []
    with h5py.File(HERE/protocol["data"], "r") as data, sdpa_kernel(SDPBackend.MATH):
        goal_groups = [data[f"goals/{g}"] for g in GOAL_IDS]
        goal_codes = host.prepare_visual(np.stack([g["pixels"][0] for g in goal_groups]),
                                         np.stack([g["proprio"][0] for g in goal_groups])).base
        goal_xy = [g["sampled_xy"][0] for g in goal_groups]
        for episode_id in EPISODES:
            episode = load_episode(data[f"episodes/{episode_id}"], host, goal_xy)
            if episode is None:
                raise ValueError("A fixed development episode became incomplete")
            batch = len(GOAL_IDS)
            sources = episode["src"]
            packed = episode["packed"]
            query_episode = dict(episode, packed=packed[:1].expand(4*batch, -1, -1))
            state = model.receiver.initial(batch, host.device)
            for j in READS:
                raw = 5*j
                last = sources[j-1].base[:, None]
                past_action = host.action_embedding(packed[:, j-1:j])[:, 0]
                remaining = goal_codes.new_full((batch, 1), (BUDGET-raw)/BUDGET)
                correct = model.receiver.prepare(state, last, past_action, goal_codes, remaining)
                wrong = model.receiver.prepare(ActivityState(state.value[swapped]), last, past_action, goal_codes, remaining)
                gain = torch.cat((correct.gain, wrong.gain, correct.gain, wrong.gain), 0)
                source = four_sources(host, sources[j], sources[j-1])
                z_all, cls_all = host.read_visual(source, gain)
                z = z_all.reshape(4, batch, -1)
                cls = cls_all.reshape(4, batch, -1)
                # Only the actual correct/current cell advances public factual S.
                old_state_difference = (state.value-state.value[swapped]).norm(dim=-1)
                state = model.receiver.advance(state, correct, z[0])
                forecast, probability = model.forecast(query_episode, j, z_all, goal_codes.repeat(4, 1))
                forecast = forecast.reshape(4, batch, HORIZON, -1)
                probability = probability.reshape(4, batch)
                cls_did = (cls[0]-cls[1])-(cls[2]-cls[3])
                z_did = (z[0]-z[1])-(z[2]-z[3])
                p_did = (probability[0]-probability[1])-(probability[2]-probability[3])
                prediction_did = (forecast[0, :, -1]-forecast[1, :, -1])-(forecast[2, :, -1]-forecast[3, :, -1])
                target = torch.stack([s.base for s in sources[j+1:j+1+HORIZON]], 1)
                mse = (forecast[:2].double()-target[None].double()).square().mean(dim=(-1, -2))
                truth = episode["y"]
                brier = (probability[:2].double()-truth[None].double()).square()
                if j == 1:
                    for difference in (old_state_difference, correct.gain-wrong.gain, cls_did, z_did, p_did):
                        if bool(torch.count_nonzero(difference)):
                            raise ArithmeticError("Zero-old-S negative control failed")
                names = ("old_state_swap_l2", "gain_swap_l2", "cls_interaction_l2", "fused_interaction_l2",
                    "fused_interaction_max_abs", "probability_interaction", "abs_probability_interaction",
                    "current_probability_correct_minus_swapped", "prediction_endpoint_interaction_l2",
                    "factual_brier_correct", "factual_brier_swapped", "factual_brier_swapped_minus_correct",
                    "factual_mse_correct", "factual_mse_swapped", "factual_mse_swapped_minus_correct")
                metrics = torch.stack((old_state_difference.double(),
                    (correct.gain-wrong.gain).flatten(1).double().norm(dim=-1),
                    cls_did.double().norm(dim=-1), z_did.double().norm(dim=-1), z_did.double().abs().amax(-1),
                    p_did.double(), p_did.double().abs(), (probability[0]-probability[1]).double(),
                    prediction_did.double().norm(dim=-1), brier[0], brier[1], brier[1]-brier[0],
                    mse[0], mse[1], mse[1]-mse[0]), 1).cpu().tolist()
                probabilities = probability.T.cpu().tolist()
                outcomes = truth.cpu().tolist()
                for k, goal_id in enumerate(GOAL_IDS):
                    p = probabilities[k]
                    key = episode_id, goal_id, raw
                    if key in historical:
                        old = historical[key]
                        if old["first_hit"] != episode["first"][k] or old["success"] != bool(outcomes[k]):
                            raise ValueError("Original factual Y/first-hit label changed")
                        error = abs(p[0]-old["full"])
                        alignment_errors.append(error)
                        if error > 1e-5+1e-5*abs(old["full"]):
                            raise ArithmeticError("Batched factual path differs from saved original forecast")
                    row = dict(episode=episode_id, goal_episode=goal_id,
                        swapped_old_state_goal_episode=GOAL_IDS[k ^ 1], raw=raw,
                        success=bool(outcomes[k]), first_hit=episode["first"][k],
                        phase=phase(episode["first"][k], raw),
                        probability_correct_current=p[0], probability_swapped_current=p[1],
                        probability_correct_previous_visual=p[2], probability_swapped_previous_visual=p[3],
                        **dict(zip(names, metrics[k])))
                    append(output, row)
                    rows.append(row)
                if j % 10 == 0 or j == READS[-1]:
                    torch.cuda.synchronize()
                    print(json.dumps(dict(episode=episode_id, raw=raw, rows=len(rows),
                                          elapsed_seconds=time.monotonic()-start)), flush=True)
            del sources, episode, query_episode, state
    torch.cuda.synchronize()
    factual_labels = {(ep, goal): (r["success"], r["first_hit"])
                      for (ep, goal, _), r in historical.items()}
    if len(rows) != 3008 or len({(r["episode"], r["goal_episode"], r["raw"]) for r in rows}) != 3008:
        raise ArithmeticError("Locked complete observation grid changed")
    if not all((r["success"], r["first_hit"]) == factual_labels[r["episode"], r["goal_episode"]] for r in rows):
        raise ArithmeticError("A factual outcome or first-hit time changed")
    did_error = max(abs((r["probability_correct_current"]-r["probability_swapped_current"])
                       -(r["probability_correct_previous_visual"]-r["probability_swapped_previous_visual"])
                       -r["probability_interaction"]) for r in rows)
    brier_error = max(abs((r["probability_swapped_current"]-r["success"])**2
                         -(r["probability_correct_current"]-r["success"])**2
                         -r["factual_brier_swapped_minus_correct"]) for r in rows)
    if did_error != 0 or brier_error != 0:
        raise ArithmeticError("Independent saved-probability arithmetic check failed")
    report = dict(schema="ant_arrival_interaction_result_v1", protocol=protocol,
        overall=summarize(rows), by_episode={str(ep):summarize([r for r in rows if r["episode"]==ep]) for ep in EPISODES},
        by_phase={name:summarize([r for r in rows if r["phase"]==name]) for name in
                  ("before_first_hit", "first_hit_at_read", "after_first_hit", "never_hit_by_deadline")},
        by_episode_and_phase={str(ep):{name:summarize([r for r in rows if r["episode"]==ep and r["phase"]==name])
            for name in ("before_first_hit", "first_hit_at_read", "after_first_hit", "never_hit_by_deadline")} for ep in EPISODES},
        by_raw={str(raw):summarize([r for r in rows if r["raw"]==raw]) for raw in range(5,236,5)},
        negative_control_raw5=summarize([r for r in rows if r["raw"]==5]),
        historical_alignment=dict(paired_rows=len(alignment_errors), max_abs_probability_difference=max(alignment_errors)),
        independent_row_audit=dict(unique_expected_rows=3008, all_factual_labels_and_first_hit_match=True,
            probability_difference_in_differences_max_error=did_error, factual_brier_difference_max_error=brier_error,
            source_episodes=list(EPISODES), goals=list(GOAL_IDS), raw_reads=list(range(5,236,5))),
        scope=dict(physical_episodes=2, declared_goals=32, reads_per_episode=47,
            goal_read_pairs=len(rows), batched_native_forecast_steps=2*47*HORIZON,
            optimizer_updates=0, environment_steps=0, downloaded_bytes=0),
        elapsed_seconds=time.monotonic()-start, peak_cuda_reserved=torch.cuda.max_memory_reserved(),
        process_peak_working_set=psutil.Process().memory_info().peak_wset,
        interpretation=[
            "The old-S transplant and previous-image/current-proprio combination are internal interventions, not naturally legal task histories or physical counterfactuals.",
            "A nonzero difference-in-differences locates visual dependence of old-S influence; usefulness is separately tested by the two current-visual factual risks.",
            "Previous-visual cells have no true-outcome risk labels. Same actual q and final goal are retained in every cell.",
            "True first-hit strata are label-side information, never given to the model. First-hit times 290/295 are outside this fixed reading domain.",
            "The swap changes a goal-conditioned persistent state. Even with current goal fixed, a redundant historical goal code could produce a visual interaction. This test does not uniquely identify which past physical fact S retains.",
            "There are two physical episodes, not 3008 independent samples. There is no action ranking, new action truth or claim of a completed mechanism from nonzero interaction alone."])
    (HERE/"arrival_interaction_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(status="completed_gpu_released_on_process_exit", elapsed_seconds=report["elapsed_seconds"],
                         overall=report["overall"], alignment=report["historical_alignment"])), flush=True)


if __name__ == "__main__":
    main()
