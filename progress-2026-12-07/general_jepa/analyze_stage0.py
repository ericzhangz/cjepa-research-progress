"""Score real Stage 0 continuations with the frozen native three-frame LeWM."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .lewm_rollout import _native_module


GAINS = (1.0, 0.8)
ROOTS = 16
FEEDBACK_END = 4
FIRST_WINDOW = slice(2, 5)
FUTURE = slice(5, 9)

# Predeclared development criteria. These are descriptive screening cutoffs,
# not hypothesis-test significance levels or validated physical task scores.
RELATIVE_MARGIN = 0.05
ABSOLUTE_MARGIN = 1e-7
MIN_DISCRIMINATING = 8
MIN_DIRECTION_ERRORS = 4
PERSISTENT_MIN_PAIRS = 10
PERSISTENT_ERROR_FRACTION = 0.4
PERSISTENT_SIGN_LEVEL = 0.05


def score_path(latents: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    distances = (latents - goal[:, None]).square().mean(dim=-1)
    return distances[:, -1] + 0.2 * distances[:, :-1].mean(dim=-1)


def summary_interval(n_positive: int, count: int):
    """Wilson interval on the declared independent root count."""
    if count == 0:
        return None
    proportion = n_positive / count
    z = 1.959963984540054
    denominator = 1 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    width = z / denominator * math.sqrt(
        proportion * (1 - proportion) / count + z * z / (4 * count * count)
    )
    return [max(0.0, center - width), min(1.0, center + width)]


def pair_row(observed: np.ndarray, predicted: np.ndarray):
    both = np.concatenate((observed, predicted))
    if both.shape != (4,) or not np.isfinite(both).all():
        raise ValueError("Expected two finite real and two finite predicted costs")
    real_delta = float(observed[1] - observed[0])
    predicted_delta = float(predicted[1] - predicted[0])
    margin = max(ABSOLUTE_MARGIN, RELATIVE_MARGIN * float(np.abs(observed).mean()))
    discriminating = abs(real_delta) >= margin
    wrong = discriminating and real_delta * predicted_delta <= 0
    chosen = int(np.argmin(predicted))
    return {
        "real_path_cost": observed.tolist(),
        "predicted_path_cost": predicted.tolist(),
        "real_cost_1_minus_0": real_delta,
        "predicted_cost_1_minus_0": predicted_delta,
        "materiality_floor": margin,
        "material_candidate_difference": discriminating,
        "native_direction_error_or_tie": wrong,
        "native_chosen_regret": float(observed[chosen] - observed.min()),
        "absolute_cost_error_mean": float(np.abs(predicted - observed).mean()),
    }


def load_records(path: Path):
    with np.load(path, allow_pickle=False) as data:
        rgb = data["rgb"]
        commands = data["commands"]
        frame_valid = data["frame_valid"]
        goal_rgb = data["goal_rgb"]
        replay_match = data["replay_match"]
        source_ids = data["source_ids"]
    if (rgb.ndim != 7 or rgb.shape[:4] != (ROOTS, 2, 2, 9)
            or rgb.shape[-1] != 3 or rgb.dtype != np.uint8):
        raise ValueError("Expected uint8 rgb [16,2,2,9,H,W,3]")
    if (commands.shape != (ROOTS, 2, 2, 8, 5, 2)
            or frame_valid.shape != rgb.shape[:4]
            or replay_match.shape != (ROOTS, 2)
            or goal_rgb.shape != (ROOTS, *rgb.shape[-3:]) or goal_rgb.dtype != np.uint8
            or source_ids.shape != (ROOTS,) or len(np.unique(source_ids)) != ROOTS):
        raise ValueError("Stage 0 schema, source count or native block geometry mismatch")
    if frame_valid.dtype != np.bool_ or replay_match.dtype != np.bool_:
        raise ValueError("Validity and replay flags must be Boolean")
    return rgb, commands, frame_valid, goal_rgb, replay_match, source_ids


def summarize_conditions(rows, persistent=False):
    results = {}
    for gain in GAINS:
        cases = [row for row in rows if row["gain"] == gain]
        completed = [row for row in cases if row["status"] == "scored"]
        material = [row for row in completed if row["material_candidate_difference"]]
        errors = [row for row in material if row["native_direction_error_or_tie"]]
        replay_pass = sum(row["replay_match"] and row["shared_factual_prefix"] for row in cases)
        minimum_pairs = PERSISTENT_MIN_PAIRS if persistent else MIN_DISCRIMINATING
        direction_error_gate = len(errors) >= MIN_DIRECTION_ERRORS and (
            not persistent or len(errors) / len(material) >= PERSISTENT_ERROR_FRACTION
        )
        results[str(gain)] = {
            "roots_declared": len(cases),
            "replay_and_factual_prefix_pass": replay_pass,
            "complete_scored_pairs": len(completed),
            "material_candidate_pairs": len(material),
            "native_direction_errors_or_ties_among_material_pairs": len(errors),
            "native_error_fraction_wilson95": summary_interval(len(errors), len(material)),
            "median_regret_on_material_pairs": (
                float(np.median([row["native_chosen_regret"] for row in material]))
                if material else None
            ),
            "required_replay_pass": len(cases),
            "replay_gate": replay_pass == len(cases),
            "discrimination_gate": len(material) >= minimum_pairs,
            "native_error_gate": direction_error_gate,
        }
    return results


def mean_underestimate(row):
    observed = np.asarray(row["real_path_cost"])
    predicted = np.asarray(row["predicted_path_cost"])
    return float((observed - predicted).mean())


def summarize_persistent(rows, conditions):
    horizons = {}
    for horizon in (1, 4):
        key = f"h{horizon}"
        by_gain = {
            gain: {row["source_id"]: row[key] for row in rows
                   if row["gain"] == gain and key in row}
            for gain in GAINS
        }
        by_root = []
        standard, pressure = (by_gain[gain] for gain in GAINS)
        matched = sorted(standard.keys() & pressure.keys())
        for source in matched:
            nominal, stressed = standard[source], pressure[source]
            nominal_bias = mean_underestimate(nominal)
            stressed_bias = mean_underestimate(stressed)
            floor = max(ABSOLUTE_MARGIN, RELATIVE_MARGIN * float(np.abs(
                nominal["real_path_cost"] + stressed["real_path_cost"]
            ).mean()))
            by_root.append({
                "source_id": source,
                "nominal_underestimate": nominal_bias,
                "pressure_underestimate": stressed_bias,
                "pressure_excess_underestimate": stressed_bias - nominal_bias,
                "materiality_floor": floor,
                "material_underestimate_and_excess": (
                    stressed_bias >= floor and stressed_bias - nominal_bias >= floor
                ),
            })
        n = len(by_root)
        k = sum(row["material_underestimate_and_excess"] for row in by_root)
        tail = sum(math.comb(n, j) for j in range(k, n + 1)) / 2**n if n else None
        horizons[key] = {
            "conditions": {
                str(gain): {
                    "scored_pairs": len(items),
                    "mean_absolute_cost_error": float(np.mean([
                        item["absolute_cost_error_mean"] for item in items.values()
                    ])) if items else None,
                    "mean_signed_underestimate": float(np.mean([
                        mean_underestimate(item) for item in items.values()
                    ])) if items else None,
                }
                for gain, items in by_gain.items()
            },
            "paired_roots": n,
            "paired_mean_absolute_cost_error": {
                str(gain): float(np.mean([items[source]["absolute_cost_error_mean"] for source in matched]))
                if n else None for gain, items in by_gain.items()
            },
            "paired_mean_pressure_excess_underestimate": float(np.mean([
                row["pressure_excess_underestimate"] for row in by_root
            ])) if n else None,
            "paired_material_underestimates": k,
            "one_sided_root_sign_tail": tail,
            "paired_rows": by_root,
        }
    h4 = horizons["h4"]
    pressure = conditions["0.8"]
    return {
        "direction_gate": pressure["discrimination_gate"] and pressure["native_error_gate"],
        "underestimate_gate": (h4["paired_roots"] >= PERSISTENT_MIN_PAIRS
                               and h4["one_sided_root_sign_tail"] < PERSISTENT_SIGN_LEVEL),
        "horizons": horizons,
    }


@torch.inference_mode()
def run(task: str, path: Path, device: str, persistent: bool = False):
    rgb, commands, frame_valid, goal_rgb, replay_match, source_ids = load_records(path)
    host = _native_module("gile_lewm").make_host(task, device)
    Context = _native_module("lewm_context").LatentContext
    if host.history_length != 3 or host.frameskip != 5:
        raise ValueError("Stage 0 requires the declared native host geometry")

    rows = []
    for index, source in enumerate(source_ids.tolist()):
        goal = host.encode_rgb(goal_rgb[index:index+1])
        both_condition_commands = commands[index]
        start = 0 if persistent else FEEDBACK_END
        comparable_candidates = np.array_equal(
            both_condition_commands[0, :, start:], both_condition_commands[1, :, start:],
            equal_nan=True,
        )
        for condition, gain in enumerate(GAINS):
            branch_rgb = rgb[index, condition]
            branch_cmd = commands[index, condition]
            available = frame_valid[index, condition]
            shared = (
                bool(available[:, :FEEDBACK_END+1].all())
                and np.array_equal(
                    branch_rgb[0, :FEEDBACK_END+1], branch_rgb[1, :FEEDBACK_END+1]
                )
                and np.array_equal(branch_cmd[0, :FEEDBACK_END], branch_cmd[1, :FEEDBACK_END])
            )
            row = {
                "source_id": source,
                "gain": gain,
                "replay_match": bool(replay_match[index, condition]),
                "shared_factual_prefix": bool(shared),
                "same_candidate_commands_across_gains": bool(comparable_candidates),
                "real_future_blocks_per_branch": available[:, FUTURE].sum(axis=1).tolist(),
            }
            if not row["replay_match"] or not shared:
                row["status"] = "invalid_factual_replay"
            elif not np.isfinite(branch_cmd).all():
                row["status"] = "invalid_public_commands"
            elif not available.all() and (not persistent or not available[:, FUTURE.start].all()):
                row["status"] = "incomplete_real_continuation"
            else:
                factual = host.encode_rgb(branch_rgb[0, FIRST_WINDOW])[None]
                prior_links = host.pack_actions(branch_cmd[0, 2:4])[None]
                context = Context(factual, prior_links, history_size=host.history_length)
                planned = host.pack_actions(branch_cmd[:, FEEDBACK_END:])
                predicted = context.repeat_interleave(2).rollout(planned, host.predict)
                goals = goal.expand(2, -1)
                if available.all():
                    real = host.encode_rgb(branch_rgb[:, FUTURE].reshape(-1, *rgb.shape[-3:]))
                    real = real.reshape(2, 4, host.latent_dim)
                    h4 = pair_row(score_path(real, goals).cpu().numpy(),
                                  score_path(predicted, goals).cpu().numpy())
                    row.update(h4)
                    row["status"] = "scored"
                    if persistent:
                        row["h4"] = h4
                        first = real[:, 0]
                else:
                    row["status"] = "incomplete_real_continuation"
                    first = host.encode_rgb(branch_rgb[:, FUTURE.start])
                if persistent:
                    row["h1"] = pair_row((first - goals).square().mean(dim=-1).cpu().numpy(),
                                         (predicted[:, 0] - goals).square().mean(dim=-1).cpu().numpy())
            rows.append(row)
    conditions = summarize_conditions(rows, persistent)
    pressure = conditions["0.8"]
    paired_replay = (all(item["replay_gate"] for item in conditions.values())
                     and all(row["same_candidate_commands_across_gains"] for row in rows))
    gate = paired_replay and pressure["discrimination_gate"] and pressure["native_error_gate"]
    result = {
        "task": task,
        "device": device,
        "records": str(path),
        "scoring": "unwhitened mean squared frozen CLS; terminal plus 0.2 mean intermediate",
        "predeclared_descriptive_screen": {
            "pressure_gain": 0.8,
            "materiality_relative_mean_pair_cost": RELATIVE_MARGIN,
            "materiality_absolute_floor": ABSOLUTE_MARGIN,
            "minimum_material_pressure_pairs": MIN_DISCRIMINATING,
            "minimum_native_pressure_errors_or_ties": MIN_DIRECTION_ERRORS,
            "same_candidate_commands_across_gains_required": True,
        },
        "conditions": conditions,
        "stage0_gate_pass": gate,
        "rows": rows,
    }
    if persistent:
        diagnostic = summarize_persistent(rows, conditions)
        result["stage0_gate_pass"] = paired_replay and (
            diagnostic["direction_gate"] or diagnostic["underestimate_gate"]
        )
        result["predeclared_descriptive_screen"].update({
            "minimum_material_pressure_pairs": PERSISTENT_MIN_PAIRS,
            "minimum_native_pressure_error_fraction": PERSISTENT_ERROR_FRACTION,
            "minimum_paired_roots_for_underestimate": PERSISTENT_MIN_PAIRS,
            "maximum_one_sided_sign_tail_exclusive": PERSISTENT_SIGN_LEVEL,
            "underestimate_rule": "H4 pressure bias and increase vs same-root nominal bias must both reach the root materiality floor",
            "same_public_commands_across_gains_required": True,
        })
        result["persistent_diagnostic"] = diagnostic
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=("pusht", "tworoom", "fourroom"), required=True)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--persistent", action="store_true", help="Use the locked persistent-gain screen")
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    result = run(args.task, args.records, args.device, args.persistent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("task", "stage0_gate_pass", "conditions")}, indent=2))


if __name__ == "__main__":
    main()
