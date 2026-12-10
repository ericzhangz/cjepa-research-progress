"""Run the locked FourRoom full-activity learning and evaluation protocol."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path, PurePosixPath
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.ant_standard_activity_data import planner_config
from general_jepa.fourroom_activity_tree_data import SPLIT, TASK_PACK, save_pt
from general_jepa.stateful_jepa import HiddenContinuationJEPA
from general_jepa.train_ant_activity_tree import CLIP_NORM, GROUNDING_WEIGHT, LEARNING_RATE, SEED
from general_jepa.train_standard_ant_activity import load_training_host, write_json


ROUNDS, REPEATS = 3, 4
EARLY = "incremental_task_early"
PHYSICAL = "incremental_physical"
CONDITIONS = {
    EARLY: ("incremental", "early", 1.0),
    PHYSICAL: ("incremental", "early", 0.0),
    "recurrent_task_early": ("recurrent", "early", 1.0),
    "incremental_task_late": ("incremental", "late", 1.0),
}
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results/fourroom_full_activity_20261210"
TASK_PACK_REF = TASK_PACK.relative_to(Path(__file__).resolve().parents[1]).as_posix()


def protocol():
    return dict(
        schema="fourroom_full_activity_v1", task="fourroom", fit=SPLIT["fit"], dev=SPLIT["dev"],
        task_pack=TASK_PACK_REF, deadline_raw=210, observation_stride=5, max_commit_raw=10,
        configured_horizon=23, planner=planner_config("fourroom_author_default"),
        planner_seed="42 + source for every official episode; carry the generator through decisions",
        sampling_seed="100000 + 10000 * round + 16 * source + repeat (one RNG per episode)",
        evaluation_round_for_sampling=4, setup="One original saved setup per source, matched across arms and repeats",
        terminal_rule="Stop at the first actual raw-step success or the original raw210 deadline",
        ranks=[0, 1, 3, 7, 15, 31, 63, 127],
        deduplication="Stable native order and clipped actually committed controls",
        scoring="Native last min(2,H) blocks squared sum; temperature uses its actual coordinate count",
        mixture=dict(learned=0.7, native=0.2, uniform=0.1),
        conditions={name: dict(mechanism=values[0], timing=values[1], activity_weight=values[2])
                    for name, values in CONDITIONS.items()},
        initialization_seed=SEED, memory_tokens=2, hidden_dim=192, lora_rank=4,
        rounds=ROUNDS, repeats_per_source=REPEATS, activities_per_batch=len(SPLIT["fit"]) * REPEATS,
        updates_per_batch=1, activity="Actual cost minus same-source leave-one-out cost, times sum log actual pi",
        grounding_weight=GROUNDING_WEIGHT, learning_rate=LEARNING_RATE, clip_norm=CLIP_NORM,
        receipt_credit="Exact entire trajectory adjoint, including trainable initial roles",
        paired_physical="Use the exact saved incremental_task_early data for each corresponding update",
        dev_evaluation="One paired episode per source and policy; soft sample and hard selection separately",
    )


def same_protocol(recorded, expected):
    """Preserve the frozen experiment across a change of workspace root."""
    task_pack = recorded.get("task_pack")
    if not isinstance(task_pack, str):
        return False
    recorded_parts = PurePosixPath(task_pack.replace("\\", "/")).parts
    expected_parts = PurePosixPath(expected["task_pack"]).parts
    if recorded_parts[-len(expected_parts):] != expected_parts:
        return False
    return dict(recorded, task_pack=expected["task_pack"]) == expected


def json_event(event):
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)


def serial_tensors(value):
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: serial_tensors(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial_tensors(item) for item in value]
    return value


def model_parameters(model):
    return {name: tensor for name, tensor in model.named_parameters() if tensor.requires_grad}


def make_model(condition, device):
    torch.manual_seed(SEED)
    host = load_training_host("fourroom", device)
    mechanism, _, _ = CONDITIONS[condition]
    model = HiddenContinuationJEPA(host, visual_dim=192, memory_tokens=2, lora_rank=4, mechanism=mechanism)
    if model.hidden_dim != 192 or model.sensor_dim != 192 or model.action_dim != 10:
        raise RuntimeError("FourRoom checkpoint does not match the locked 192/192/10 dimensions")
    return model.eval()


def copy_parameters(model, saved):
    parameters = model_parameters(model)
    if set(parameters) != set(saved):
        raise ValueError("Checkpoint parameter list does not match the frozen architecture")
    with torch.no_grad():
        for name, parameter in parameters.items():
            value = saved[name]
            if parameter.shape != value.shape or not bool(value.isfinite().all()):
                raise ValueError(f"Invalid checkpoint tensor {name}")
            parameter.copy_(value)


def round_directory(output, condition, number):
    return output / condition / f"round_{number}"


def episode_path(directory, source, repeat):
    return directory / "episodes" / f"source{source:02d}_repeat{repeat}.pt"


def sampling_seed(number, source, repeat):
    return 100_000 + 10_000 * number + 16 * source + repeat


def read_episode(path, source, repeat, number):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if (packet["source"], packet["repeat"], packet["sampling_seed"]) != (source, repeat, sampling_seed(number, source, repeat)):
        raise ValueError(f"Episode identity differs from the locked sampling assignment: {path}")
    return packet["episode"]


def shared_setup(output, host, payload, source):
    from general_jepa.fourroom_full_activity import make_setup

    path = output / "setups" / f"source{source:02d}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    value = serial_tensors(make_setup(host, payload, source))
    save_pt(path, value)
    return value


def collect_saved(output, directory, model, frozen_host, payload, timing, source, repeat, number,
                  *, selection="sample", collect_probes=True):
    from general_jepa.fourroom_full_activity import collect_episode

    path = episode_path(directory, source, repeat)
    if path.exists():
        return read_episode(path, source, repeat, number)
    path.parent.mkdir(parents=True, exist_ok=True)
    seed = sampling_seed(number, source, repeat)
    setup = shared_setup(output, frozen_host, payload, source)
    began = time.perf_counter()
    json_event(dict(event="episode_started", directory=str(directory), source=source,
                    repeat=repeat, sampling_seed=seed, selection=selection))
    episode = collect_episode(model, frozen_host, payload, source, repeat, seed, timing=timing,
                              setup_snapshot=setup, selection=selection, collect_probes=collect_probes)
    episode = serial_tensors(episode)
    episode.pop("setup_snapshot", None)
    save_pt(path, dict(source=source, repeat=repeat, sampling_seed=seed, episode=episode))
    json_event(dict(event="episode_saved", path=str(path), source=source, repeat=repeat,
                    success=bool(episode["success"]), seconds=time.perf_counter() - began))
    return episode


def verify_real_path(output, model, episodes):
    from general_jepa.full_activity_adjoint import check_adjoint_consistency

    report = output / "REAL_PATH_ADJOINT.json"
    if report.exists():
        if not json.loads(report.read_text(encoding="utf-8"))["passed"]:
            raise RuntimeError("A failed real-path gradient contract must be resolved before training")
        return True
    for episode in episodes:
        if sum(item["observed"] is not None for item in episode["blocks"][:3]) != 3:
            continue
        if sum(item["block_index"] < 3 for item in episode["decisions"]) < 2:
            continue
        result = check_adjoint_consistency(model, episode, timing="early", max_blocks=3)
        write_json(report, dict(passed=True, source=episode["source"], blocks=3, decisions=2,
                                metrics=result))
        json_event(dict(event="real_path_adjoint_passed", report=str(report)))
        return True
    return False


def train_condition(output, condition, device, frozen_host, payload):
    from general_jepa.full_activity_adjoint import activity_batch_gradients

    model = make_model(condition, device)
    parameters = model_parameters(model)
    storage = {parameter.untyped_storage().data_ptr() for parameter in frozen_host.parameters()}
    if any(parameter.untyped_storage().data_ptr() in storage for parameter in model.parameters()):
        raise RuntimeError("The acting native generator aliases learned model parameters")
    optimizer = torch.optim.AdamW(parameters.values(), lr=LEARNING_RATE)
    _, timing, activity_weight = CONDITIONS[condition]
    records = []
    for number in range(1, ROUNDS + 1):
        directory = round_directory(output, condition, number)
        directory.mkdir(parents=True, exist_ok=True)
        committed = directory / "checkpoint.pt"
        report = directory / "UPDATE.json"
        if committed.exists():
            packet = torch.load(committed, map_location="cpu", weights_only=True)
            if (packet["condition"], packet["round"]) != (condition, number):
                raise ValueError(f"Checkpoint identity differs from assigned update: {committed}")
            copy_parameters(model, packet["parameters"])
            optimizer.load_state_dict(packet["optimizer"])
            report_record = packet["update"]
            if not report.exists():
                write_json(report, report_record)
            records.append(report_record)
            continue
        if report.exists():
            raise RuntimeError(f"Update report exists without its durable checkpoint: {report}")
        rollout_directory = round_directory(output, EARLY, number) if condition == PHYSICAL else directory
        episodes = []
        for source in SPLIT["fit"]:
            for repeat in range(REPEATS):
                if condition == PHYSICAL:
                    episode = read_episode(episode_path(rollout_directory, source, repeat), source, repeat, number)
                else:
                    episode = collect_saved(output, directory, model, frozen_host, payload,
                                            timing, source, repeat, number)
                episodes.append(episode)
                if condition == EARLY and number == 1 and not (output / "REAL_PATH_ADJOINT.json").exists():
                    verify_real_path(output, model, [episode])
        if not (output / "REAL_PATH_ADJOINT.json").is_file():
            raise RuntimeError("No actual two-decision prefix has passed the full-auto-diff equivalence check")
        if len(episodes) != len(SPLIT["fit"]) * REPEATS:
            raise RuntimeError("One update requires the complete 24-episode batch")
        optimizer.zero_grad(set_to_none=True)
        began = time.perf_counter()
        json_event(dict(event="exact_adjoint_started", condition=condition, round=number))

        def progress(completed, total):
            json_event(dict(event="exact_adjoint_progress", condition=condition, round=number,
                            completed=completed, total=total, seconds=time.perf_counter() - began))

        metrics = activity_batch_gradients(model, episodes, timing=timing, activity_weight=activity_weight,
                                           grounding_weight=GROUNDING_WEIGHT, progress_hook=progress)
        invalid = [name for name, parameter in parameters.items()
                   if parameter.grad is None or not bool(parameter.grad.isfinite().all())]
        if invalid:
            raise FloatingPointError(f"Missing or nonfinite exact gradients: {invalid}")
        norm = float(torch.nn.utils.clip_grad_norm_(parameters.values(), CLIP_NORM, error_if_nonfinite=True))
        optimizer.step()
        if any(not bool(value.isfinite().all()) for value in parameters.values()):
            raise FloatingPointError("Optimizer produced nonfinite parameters")
        record = dict(condition=condition, round=number, committed_updates=number,
                      fit_by_source={str(source): [bool(episodes[i * REPEATS + repeat]["success"])
                                                   for repeat in range(REPEATS)]
                                     for i, source in enumerate(SPLIT["fit"])},
                      optimization_seconds=time.perf_counter() - began,
                      gradient_preclip_l2=norm, activity_gradient_applied=bool(activity_weight and metrics["activity_grad_norm"] > 0),
                      rollout_directory=str(rollout_directory), metrics=metrics)
        save_pt(committed, dict(condition=condition, round=number, update=record,
                               parameters={name: value.detach().cpu() for name, value in parameters.items()},
                               optimizer=optimizer.state_dict()))
        write_json(report, record)
        records.append(record)
        json_event(dict(event="update_committed", **record))
    return records


def evaluate(output, device, frozen_host, payload, trained):
    results = []
    for condition in ["published_lewm", *trained]:
        model = None
        timing = "early"
        modes = ("hard",)
        if condition != "published_lewm":
            model = make_model(condition, device)
            checkpoint = round_directory(output, condition, ROUNDS) / "checkpoint.pt"
            copy_parameters(model, torch.load(checkpoint, map_location="cpu", weights_only=True)["parameters"])
            timing = CONDITIONS[condition][1]
            modes = ("sample", "hard", "direct_native") if condition == EARLY else ("sample", "hard")
        for mode in modes:
            directory = output / "evaluation" / condition / mode
            episodes = {}
            for source in SPLIT["dev"]:
                episode = collect_saved(output, directory, model, frozen_host, payload, timing,
                                        source, 0, ROUNDS + 1, selection=mode, collect_probes=True)
                episodes[source] = episode
                decisions, blocks = episode["decisions"], episode["blocks"]
                receipt_mse = [float((item["issued_prediction"] - item["observed"]).square().mean())
                               for item in blocks if item["observed"] is not None
                               and item["issued_prediction"] is not None]
                probes = [item["probe_mse_by_block"] for item in decisions if "probe_mse_by_block" in item]
                probe_blocks = sum(item.numel() for item in probes)
                results.append(dict(condition=condition, selection=mode, source=source,
                                    success=bool(episode["success"]),
                                    first_hit_raw=episode["first_hit_raw"],
                                    timing=timing, raw_steps=episode["raw_steps"], decisions=len(decisions),
                                    receipt_count=len(receipt_mse),
                                    receipt_mse=sum(receipt_mse) / len(receipt_mse) if receipt_mse else None,
                                    probe_block_count=probe_blocks,
                                    probe_mse=sum(float(item.sum()) for item in probes) / probe_blocks if probe_blocks else None,
                                    totals=dict(episode_seconds=episode["seconds"],
                                                **{key: sum(item[key] for item in decisions) for key in (
                                                    "response_seconds", "planner_seconds", "candidate_seconds", "probe_seconds")},
                                                **{key: sum(item[key] for item in blocks) for key in (
                                                    "issue_seconds", "submit_seconds")}),
                                    trace=str(episode_path(directory, source, 0))))
                write_json(output / "EVALUATION.json", results)
            if condition == EARLY and mode == "hard":
                from general_jepa.full_activity_interventions import preparation_interventions

                write_json(output / "PREPARATION_INTERVENTIONS.json", preparation_interventions(model, episodes))
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def run(output, device):
    output.mkdir(parents=True, exist_ok=True)
    (output / "setups").mkdir(exist_ok=True)
    locked = protocol()
    protocol_file = output / "PROTOCOL.json"
    if protocol_file.exists():
        if not same_protocol(json.loads(protocol_file.read_text(encoding="utf-8")), locked):
            raise ValueError("The frozen activity protocol differs from this run directory")
    else:
        write_json(protocol_file, locked)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(.75, device)
    payload = torch.load(TASK_PACK, map_location="cpu", mmap=True, weights_only=False)
    frozen_host = load_training_host("fourroom", device).eval().requires_grad_(False)
    with sdpa_kernel(SDPBackend.MATH):
        trained = {}
        for condition in CONDITIONS:
            trained[condition] = train_condition(output, condition, device, frozen_host, payload)
            write_json(output / "FIT.json", trained)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if condition == PHYSICAL and not any(row["activity_gradient_applied"] for row in trained[EARLY]):
                result = dict(status="no_activity_credit_in_three_rounds", conditions=trained)
                write_json(output / "RESULT.json", result)
                return result
        evaluation = evaluate(output, device, frozen_host, payload, trained)
    result = dict(status="complete", conditions=trained, evaluation=evaluation)
    write_json(output / "RESULT.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    run(args.output.resolve(), torch.device(args.device))


if __name__ == "__main__":
    main()
