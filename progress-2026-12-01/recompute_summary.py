"""Recompute the release summary from saved JSON and JSONL records."""

from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "prbd_lewm_tension_20261130"
ANT = RUN / "ant_activity"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def raw10_deployment_task(task_id):
    folder = ANT / "receiver_deployment"
    arms = ("full", "no_prep")
    steps = [rows(folder / f"task{task_id}_{arm}_steps.jsonl") for arm in arms]
    assert all([row["raw_step"] for row in trace] == list(range(1, 351)) for trace in steps)
    for left, right in zip(*steps):
        if left["raw_step"] > 10:
            break
        assert left["executed_action"] == right["executed_action"]
        assert left["xy"] == right["xy"]
    cost_calls = [rows(folder / f"task{task_id}_{arm}_cost_calls.jsonl") for arm in arms]
    initial = [next(row for row in calls if row["raw_step"] == 10) for calls in cost_calls]
    assert all(row["candidates_shape"] == [1, 16, 22, 40] and row["action_gradient"] for row in initial)
    full, zero = (row["costs"][0] for row in initial)
    pairs = list(combinations(range(len(full)), 2))
    assert len(set(full)) == len(set(zero)) == 16
    return {
        "task": task_id,
        "raw_step": 10,
        "matched_prefix_controls": 10,
        "initial_scores_changed": sum(a != b for a, b in zip(full, zero)),
        "candidate_pairs": len(pairs),
        "rank_reversals": sum((full[i] < full[j]) != (zero[i] < zero[j]) for i, j in pairs),
        "first_ranked_index_each": [min(range(16), key=cost.__getitem__) for cost in (full, zero)],
        "first_different_executed_control": next(
            a["raw_step"] for a, b in zip(*steps) if a["executed_action"] != b["executed_action"]
        ),
        "completed_success_each": [trace[-1]["cumulative_success"][0] for trace in steps],
    }


def coarse_observation():
    first, second = ((Fraction(2, 5), Fraction(1, 5)),
                     (Fraction(1, 10), Fraction(4, 5)))
    masses = [sum(p) for p in (first, second)]
    means = [-p[0] / mass for p, mass in zip((first, second), masses)]
    pooled = -(first[0] + second[0]) / sum(masses)
    loss = sum(mass * (response - pooled) ** 2 for mass, response in zip(masses, means)) / 2
    return {"coarse_event_means": list(map(str, means)), "merged_mean": str(pooled),
            "additional_squared_risk": str(loss)}


def build_summary():
    factual = [r for r in rows(ANT / "extension_learning/factual_rows.jsonl") if r["episode"] in (48, 49)]
    assert len(factual) == 192
    interaction = rows(ANT / "arrival_interaction_rows.jsonl")
    assert len(interaction) == 3008
    raw10 = [r for r in interaction if r["raw"] == 10]
    assert len(raw10) == 64
    hits = sorted([r["episode"], r["goal_episode"], r["first_hit"]] for r in raw10
                  if r["first_hit"] is not None)
    arrival = load(ANT / "original_goal_data/first_arrival_learning/summary.json")["all"]
    partial = load(ANT / "original_goal_data/first_arrival_deployment/partial_verification.json")
    push = load(RUN / "sequence_joint/candidate_readout/rows.json")
    point_by_root = {r["root"]: r["readouts"]["point"] for r in push}
    visual = load(RUN / "native_visual_receive_check.json")
    return {
        "pusht": {
            "native_zero_gain_projected_max_abs_difference": visual["zero_gain_projected_max_abs_difference"],
            "native_nonzero_gain_projected_max_abs_shift": visual["nonzero_gain_projected_max_abs_shift"],
            "native_predictor_gain_gradient_norm": visual["native_predictor_gain_gradient_norm"],
            "candidate_roots": len(point_by_root),
            "sealed_candidates_total": sum(r["candidates_total"] for r in point_by_root.values()),
            "sealed_successful_candidates": sum(r["candidates_successful"] for r in point_by_root.values()),
        },
        "ant_factual": {
            "train_updates": len(rows(ANT / "extension_learning/training.jsonl")),
            "development_physical_episodes": 2,
            "development_rows": len(factual),
            "brier_full": mean((r["full"] - r["success"]) ** 2 for r in factual),
            "brier_no_prep": mean((r["no_prep"] - r["success"]) ** 2 for r in factual),
            "mse_full": mean(r["full_mse"] for r in factual),
            "mse_no_prep": mean(r["no_prep_mse"] for r in factual),
            "exact_late_max_abs_probability_difference": max(abs(r["full"] - r["exact_late"]) for r in factual),
        },
        "ant_arrival_interaction": {
            "rows": len(interaction),
            "mean_fused_interaction_l2": mean(r["fused_interaction_l2"] for r in interaction),
            "brier_gain_correct_current_vs_swapped": mean(r["factual_brier_swapped_minus_correct"] for r in interaction),
            "raw10_rows": len(raw10),
            "raw10_forecast_last_raw_step": 125,
            "activity_deadline_raw_step": 350,
            "raw10_first_hits_by_activity_deadline": hits,
            "raw10_hits_by_forecast_last_step": sum(hit[-1] <= 125 for hit in hits),
        },
        "ant_native_last2_deployment": [raw10_deployment_task(task) for task in (0, 1)],
        "ant_first_arrival_offline": {key: arrival[key] for key in (
            "roots", "physical_episodes", "full_brier", "no_prep_brier",
            "clock_brier", "past_component", "continuation_component"
        )},
        "ant_first_arrival_deployment": {key: partial[key] for key in (
            "complete_final_group", "actual_controls", "runs", "unattempted_runs"
        )},
        "finite_observation_example": coarse_observation(),
    }


if __name__ == "__main__":
    print(json.dumps(build_summary(), ensure_ascii=False, indent=2, allow_nan=False))
