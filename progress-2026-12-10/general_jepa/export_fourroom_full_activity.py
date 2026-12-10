"""Export an index and compact JSONL shards of committed FourRoom activity receipts."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


DECISION_TIMES = ("planner_seconds", "candidate_seconds", "response_seconds", "probe_seconds")
BLOCK_TIMES = ("issue_seconds", "submit_seconds")


def probe_summaries(decision, goal):
    summaries = []
    for row, index in enumerate(decision["probe_indices"].tolist()):
        observed = decision["probe_observations"][row]
        distances = decision["probe_distances"][row]
        errors = decision.get("probe_mse_by_block")
        summaries.append(dict(
            candidate_index=index, observed_blocks=len(observed), raw_steps=len(distances),
            minimum_distance=float(distances.min()), terminal_distance=float(distances[-1]),
            true_last_two_score=float((observed[-2:] - goal).square().sum()),
            prediction_mse_by_block=None if errors is None else errors[row].tolist(),
        ))
    return summaries


def decision_summary(decision, goal):
    count, horizon, _ = decision["candidates"].shape
    summary = {key: decision[key] for key in (
        "block_index", "raw_start", "raw_end", "selected_index", "native_index", "temperature",
        "selected_probability", *DECISION_TIMES)}
    for key in ("scores", "native_scores", "probabilities", "mixed_probabilities"):
        summary[key] = decision[key].tolist()
    record = decision["native_record"]
    summary.update(candidate_count=count, horizon_blocks=horizon,
                   optimized_bank_size=len(decision["native_bank_costs"]),
                   distinct_candidate_ranks=record.get("selected_distinct_ranks"),
                   candidate_final_ranks=record.get("selected_final_ranks"),
                   true_probes=probe_summaries(decision, goal))
    return summary


def block_summary(block):
    observed = block["observed"]
    issued = block["issued_prediction"]
    grounding_mse = None if observed is None or issued is None else float((issued - observed).square().mean())
    summary = {key: block[key] for key in ("raw_start", "raw_end", *BLOCK_TIMES)}
    for key in ("action", "issued_controls", "commanded_controls", "actual_controls", "xy", "distances", "success"):
        summary[key] = block[key].tolist()
    summary.update(observation_complete=observed is not None,
                   terminal_observation_partial=block["partial_observed"] is not None,
                   hidden_committed=block["hidden_after"] is not None,
                   prediction_mse=grounding_mse)
    return summary


def activity_summary(path, root, protocol):
    relative = path.relative_to(root)
    packet = torch.load(path, map_location="cpu", weights_only=True)
    episode = packet["episode"]
    source, repeat, seed = (episode[key] for key in ("source", "repeat", "sampling_seed"))
    if (source, repeat, seed) != tuple(packet[key] for key in ("source", "repeat", "sampling_seed")):
        raise ValueError(f"Inconsistent receipt identity at {relative.as_posix()}")
    if relative.name != f"source{source:02d}_repeat{repeat}.pt":
        raise ValueError(f"Receipt filename disagrees with the recorded activity at {relative.as_posix()}")

    if relative.parts[0] == "closed_loop":
        phase, condition, _, _ = relative.parts
        round_number = None
        selection = episode["selection"]
    elif relative.parts[0] == "evaluation":
        phase, condition, selection, _, _ = relative.parts
        round_number = protocol["evaluation_round_for_sampling"]
        if selection != episode["selection"]:
            raise ValueError(f"Receipt stored under the wrong evaluation policy at {relative.as_posix()}")
    else:
        phase = "training"
        condition, round_dir, _, _ = relative.parts
        round_number = int(round_dir.removeprefix("round_"))
        selection = episode["selection"]
    group = relative.parent.parent.as_posix()
    blocks = [block_summary(block) for block in episode["blocks"]]
    decisions = [decision_summary(decision, episode["goal"]) for decision in episode["decisions"]]
    totals = dict(episode_seconds=episode["seconds"])
    totals.update({key: sum(decision[key] for decision in decisions) for key in DECISION_TIMES})
    totals.update({key: sum(block[key] for block in blocks) for key in BLOCK_TIMES})
    return dict(group=group, phase=phase, condition=condition, round=round_number, source=source, repeat=repeat,
                selection=selection, preparation_timing=episode["timing"], success=bool(episode["success"]),
                cost=episode["cost"], first_hit_raw=episode["first_hit_raw"], raw_steps=episode["raw_steps"],
                decision_count=len(decisions), executed_block_count=len(blocks),
                complete_observation_count=sum(block["observation_complete"] for block in blocks),
                sampling_seed=seed, planner_seed=episode["planner_seed"], warm_start=episode["planner_warm_start"],
                initial_anchor=episode["initial_anchor"].tolist(), goal=episode["goal"].tolist(),
                times=totals, decisions=decisions, executed_blocks=blocks, local_receipt_ref=relative.as_posix())


def detail_ref(path, root):
    source = path.name.split("_repeat", 1)[0]
    return Path("activity_details") / path.parent.parent.relative_to(root) / f"{source}.jsonl"


def export_activities(input_dir, output_dir):
    protocol = json.loads((input_dir / "PROTOCOL.json").read_text(encoding="utf-8"))
    record_name = next((name for name in ("RESULT.json", "STOPPED_BY_SCOPE_CHANGE.json", "STATUS.json")
                        if (input_dir / name).is_file()), None)
    record = json.loads((input_dir / record_name).read_text(encoding="utf-8")) if record_name else {}
    run_status = record.get("status", "no_final_result_committed")
    interrupted = record.get("interrupted_round", {}).get("directory")
    completed = {Path(item["checkpoint"]).parent.as_posix() for item in record.get("completed_rounds", [])}
    files = sorted([*input_dir.glob("*/round_*/episodes/source*_repeat*.pt"),
                    *input_dir.glob("evaluation/*/*/episodes/source*_repeat*.pt"),
                    *input_dir.glob("closed_loop/*/episodes/source*_repeat*.pt")])
    counts = Counter()
    successes = Counter()
    shards = {}
    summaries = []
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging_name:
        staging = Path(staging_name)
        for reference, paths in groupby(files, key=lambda path: detail_ref(path, input_dir)):
            shard = staging / reference
            shard.parent.mkdir(parents=True, exist_ok=True)
            with shard.open("w", encoding="utf-8", newline="\n") as stream:
                for line_number, path in enumerate(paths, 1):
                    row = activity_summary(path, input_dir, protocol)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                    group = row["group"]
                    counts[group] += 1
                    successes[group] += row["success"]
                    if line_number == 1:
                        shards.setdefault(group, []).append(reference.as_posix())
                    compact = {key: value for key, value in row.items()
                               if key not in {"initial_anchor", "goal", "decisions", "executed_blocks"}}
                    errors = [block["prediction_mse"] for block in row["executed_blocks"]
                              if block["prediction_mse"] is not None]
                    compact.update(detail_ref=reference.as_posix(), detail_line=line_number,
                                   mean_receipt_mse=sum(errors) / len(errors) if errors else None)
                    summaries.append(compact)

        index = staging / "EPISODE_SUMMARY.json"
        summary = dict(run_status=run_status, recorded_activities=len(summaries), activities=summaries)
        index.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")

        manifest = dict(schema="fourroom_full_activity_public_receipts_v1", run_status=run_status,
                        episode_summary=index.name, recorded_activities=sum(counts.values()),
                        groups={group: dict(recorded=count, successes=successes[group], details=shards[group], expected=(
                            len(protocol["closed_loop_sources"]) if group.startswith("closed_loop/")
                            else len(protocol["dev"]) if group.startswith("evaluation/")
                            else protocol["activities_per_batch"])) for group, count in counts.items()},
                        paired_physical_data=protocol.get("paired_physical", protocol.get("paired_update")),
                        round_scope="Training round identifies the batch collected before that update. Evaluation round "
                                    "identifies the sampling seed schedule.",
                        data_scope="Snapshot of committed activity receipts. Each local_receipt_ref is relative to the "
                                   "original run, where complete archives, candidate tensors, RNG state and raw latents live.",
                        probe_scope="True probe scores summarize physically executed fixed candidates over the local "
                                    "planning horizon. Complete activity outcomes come from the actual policy trajectory.",
                        score_scope="In direct_native evaluation, native scores and rank-zero index belong to the "
                                    "native optimizer using cJEPA as its prediction model.")
        for group, metadata in manifest["groups"].items():
            if group == interrupted or group in completed:
                metadata["update_committed"] = group in completed
        manifest_path = staging / "ACTIVITY_MANIFEST.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                 encoding="utf-8", newline="\n")
        for references in shards.values():
            for reference in references:
                destination = output_dir / reference
                destination.parent.mkdir(parents=True, exist_ok=True)
                (staging / reference).replace(destination)
        index.replace(output_dir / index.name)
        manifest_path.replace(output_dir / manifest_path.name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Run directory containing committed receipts")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the summary, detail shards and manifest")
    args = parser.parse_args()
    print(json.dumps(export_activities(args.input, args.output), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
