"""Recompute the release summary from saved JSON and JSONL records."""

from fractions import Fraction
from itertools import combinations
import json
from math import isclose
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


def paired_receipt_summary():
    replay = load(ANT / "paired_receipt_replay.json")
    cases = replay["ordered_rows"]
    assert len(cases) == 64
    assert {(row["episode"], row["goal"]) for row in cases} == {
        (episode, goal) for episode in (48, 49) for goal in range(10, 42)
    }
    differences = [abs(row["probability_full"] - row["probability_replaced_gain"]) for row in cases]
    gains = []
    for row in cases:
        y = int(row["success"])
        full = row["probability_full"]
        other = row["probability_replaced_gain"]
        gain = (other - y) ** 2 - (full - y) ** 2
        assert isclose(gain, row["brier_replaced_minus_full"], rel_tol=1e-8, abs_tol=1e-16)
        gains.append(gain)
    return {
        "physical_episodes": 2,
        "rows": len(cases),
        "second_gain_l2_mean": mean(row["second_gain_l2"] for row in cases),
        "second_received_rms_mean": mean(row["second_received_rms"] for row in cases),
        "mean_probability_absolute_difference": mean(differences),
        "max_probability_absolute_difference": max(differences),
        "brier_gain": mean(gains),
    }


def matched_reception_summary(split, episode_ids):
    base = ANT / "original_goal_data"
    folder = base / f"matched_reception_{split}"
    scores = rows(folder / "rows.jsonl")
    paired_receipts = rows(folder / "paired_receipts.jsonl")
    training = rows(base / "matched_reception_learning" / "training.jsonl")
    assert len(scores) == len(episode_ids) * 700
    assert len(paired_receipts) == len(episode_ids) * 16
    assert {row["episode"] for row in scores} == set(episode_ids)
    assert set(episode_ids).isdisjoint(row["episode"] for row in training)
    arms = ("matched_early", "matched_late")
    for arm in arms:
        assert [row["episode"] for row in training if row["arm"] == arm] == list(range(1559, 1571))
    original = [row for row in scores if row["kind"] == "original"]
    arm_scores = {arm: [r for r in original if r["program"] == arm] for arm in arms}
    zero = [r for r in original if r["program"] == "zero_write" and r["model_arm"] == arms[0]]
    clock = [r for r in original if r["program"] == "clock"]
    for sample in (*arm_scores.values(), zero, clock):
        assert {(r["episode"], r["root"]) for r in sample} == {
            (episode, root) for episode in episode_ids for root in range(70)
        }
        assert len(sample) == len(episode_ids) * 70
    early, late = arm_scores.values()
    early_receipts = [r for r in paired_receipts if r["model_arm"] == arms[0]]
    late_receipts = [r for r in paired_receipts if r["model_arm"] == arms[1]]
    assert len(early_receipts) == len(late_receipts) == len(episode_ids) * 8
    assert all(r["gain_delta_l2"] == r["replaced_minus_factual"]["nll"] == 0 for r in late_receipts)
    return {
        "physical_episodes": len(episode_ids),
        "score_rows": len(scores),
        "paired_receipts": len(paired_receipts),
        "original_category_counts": [sum(r["category"] == k for r in early) for k in range(3)],
        "original_nll": {name: mean(r["nll"] for r in sample) for name, sample in
                         (("early", early), ("late", late), ("zero_write", zero), ("training_clock", clock))},
        "original_episodes_favoring_early": sum(
            mean(r["nll"] for r in early if r["episode"] == episode) <
            mean(r["nll"] for r in late if r["episode"] == episode) for episode in episode_ids
        ),
        "early_receipt_gain_rows_changed": sum(r["gain_delta_l2"] > 0 for r in early_receipts),
        "early_receipt_max_absolute_nll_difference": max(
            abs(r["replaced_minus_factual"]["nll"]) for r in early_receipts
        ),
    }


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
        "ant_paired_receipt": paired_receipt_summary(),
        "ant_matched_reception_development": matched_reception_summary("development", range(1571, 1575)),
        "ant_matched_reception_holdout": matched_reception_summary("unseen", range(1575, 1591)),
        "finite_observation_example": coarse_observation(),
    }


if __name__ == "__main__":
    print(json.dumps(build_summary(), ensure_ascii=False, indent=2, allow_nan=False))
