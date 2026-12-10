"""Recount published activity results without a model or simulator."""

import json
import math
from collections import Counter
from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "general_jepa/results"
RUN = RESULTS / "ant_incremental_20261210"


def load(path):
    return json.loads((RUN / path).read_text(encoding="utf-8"))


def verify_current_activity():
    def read(path):
        return json.loads((RESULTS / path).read_text(encoding="utf-8"))

    ant = "ant_author_default_20261210"
    valid = read(f"{ant}/VALID_CAPACITY.json")
    assert (valid["successes"], valid["total"]) == (1, 4)
    assert [row["source"] for row in valid["tasks"]] == [0, 1, 2, 3]
    for row in valid["tasks"]:
        source = row["source"]
        folder = RESULTS / ant
        if source:
            folder = folder / "isolated_repairs" / f"task{source}"
        logs = folder / "tasks"
        steps = [json.loads(line) for line in (logs / f"task{source}_steps.jsonl").read_text().splitlines()]
        solves = [json.loads(line) for line in (logs / f"task{source}_solves.jsonl").read_text().splitlines()]
        assert [event["raw"] for event in steps] == list(range(1, 351))
        assert len(solves) == row["valid_planning_rgb"] == 37
        assert row["valid_actual_rgb"] == 70 and row["solver_seed"] == 42 + source
        assert all(solve["native_record"]["num_samples"] == 100 for solve in solves)
        hit = next((event["raw"] for event in steps if event["success"]), -1)
        assert hit == row["first_hit_raw"] == (247 if source == 1 else -1)
    print("AntMaze author budget: 1/4 valid successes, first hit raw247")

    for name, sources, leaves, hits, stage in (
        ("ant_author_activity_20261210", 4, 16, 4, "fit_gate_failed"),
        ("fourroom_native_activity_20261210", 10, 40, 24, "complete"),
        ("fourroom_native_recovery_20261210", 6, 18, 10, "fit_gate_failed"),
    ):
        collection = read(f"{name}/COLLECTION.json")
        rows = collection["by_source"]
        costs = [cost for row in rows for cost in row["leaf_costs"]]
        assert collection["status"] == stage
        assert (len(rows), len(costs), costs.count(0)) == (sources, leaves, hits)
        assert all(len(set(row["leaf_costs"])) == 1 and not row["mixed_terminal"] for row in rows)
        if stage == "fit_gate_failed":
            assert collection["dev_stage"] == "unrun"
        print(f"{name}: {hits}/{leaves} successful leaves, no mixed roots")

    training = read("fourroom_native_recovery_20261210/learning/REPORT.json")
    assert training["status"] == "activity_learning_blocked_by_coverage"
    assert training["activity_gradient_mode"] == "full"
    assert not training["training_started"] and training["optimizer_updates"] == 0
    print("Formal full-gradient entry: stopped before model loading, 0 optimizer updates")


def verify_receipt_shards(folder, run_status):
    manifest = json.loads((folder / "ACTIVITY_MANIFEST.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / manifest["episode_summary"]).read_text(encoding="utf-8"))
    assert manifest["run_status"] == summary["run_status"] == run_status
    activities = summary["activities"]
    assert len(activities) == summary["recorded_activities"] == manifest["recorded_activities"]
    indexed = {(row["group"], row["source"], row["repeat"]): row for row in activities}
    counts = Counter(row["group"] for row in activities)
    assert len(indexed) == len(activities) and counts.keys() == manifest["groups"].keys()
    seen = set()
    for group, info in manifest["groups"].items():
        assert counts[group] == info["recorded"] == info["expected"]
        assert sum(row["success"] for row in activities if row["group"] == group) == info["successes"]
        for rel in info["details"]:
            for index, line in enumerate((folder / rel).read_text(encoding="utf-8").splitlines(), 1):
                row = json.loads(line)
                identity = (group, row["source"], row["repeat"])
                assert identity not in seen
                seen.add(identity)
                entry = indexed[identity]
                assert (entry["detail_ref"], entry["detail_line"]) == (rel, index)
                assert row["success"] == entry["success"] and row["cost"] == int(not row["success"])
                assert len(row["decisions"]) == entry["decision_count"]
                assert row["executed_blocks"][-1]["raw_end"] == entry["raw_steps"]
                hits = [block["raw_start"] + i + 1 for block in row["executed_blocks"]
                        for i, success in enumerate(block["success"]) if success]
                assert (hits[0] if hits else -1) == row["first_hit_raw"] == entry["first_hit_raw"]
                assert bool(hits) == row["success"]
                assert entry["raw_steps"] == (hits[0] if hits else 210)
    assert seen == indexed.keys()
    return manifest, indexed


def verify_full_fourroom():
    original = RESULTS / "fourroom_full_activity_20261210"
    audit = RESULTS / "fourroom_first_update_audit_20261210"

    def read(folder, name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    stopped = read(original, "STOPPED_BY_SCOPE_CHANGE.json")
    manifest, original_episodes = verify_receipt_shards(original, stopped["status"])
    assert len(original_episodes) == 72
    for record in stopped["completed_rounds"]:
        checkpoint = original / record["checkpoint"]
        group = checkpoint.parent.relative_to(original).as_posix()
        update = read(checkpoint.parent, "UPDATE.json")
        assert checkpoint.is_file() and manifest["groups"][group]["update_committed"]
        assert manifest["groups"][group]["successes"] == record["successes"]
        assert sum(row["decision_count"] for row in original_episodes.values()
                   if row["group"] == group) == record["decision_count"]
        assert update["activity_gradient_applied"] and math.isfinite(update["metrics"]["activity_grad_norm"])
        for source, outcomes in update["fit_by_source"].items():
            observed = [original_episodes[(group, int(source), repeat)]["success"]
                        for repeat in range(len(outcomes))]
            assert outcomes == observed
    group = stopped["interrupted_round"]["directory"]
    assert not manifest["groups"][group]["update_committed"]
    assert manifest["groups"][group]["recorded"] == stopped["interrupted_round"]["activity_receipts"] == 24
    assert not (original / group / "checkpoint.pt").exists()

    status = read(audit, "STATUS.json")
    totals = read(audit, "RECEIPT_AUDIT.json")["totals"]
    assert (totals["episodes"], totals["decisions"], totals["successes"]) == (24, 522, 2)
    assert status["status"] == "complete" and status["active_source_groups"] == [7, 11]
    reconstructed = read(audit, "FIRST_UPDATE_AUDIT.json")
    assert reconstructed["status"] == "matched_full_batch"
    assert set(reconstructed["nonzero_source_activity"]) == {"7", "11"}
    assert (audit / reconstructed["archived_update"]).is_file()
    assert read(audit, "LATE_DECISION_CREDIT.json")["initial_roles_gradient_l2"] > 0
    fixed = read(audit, "FIXED_BATCH.json")
    assert set(fixed["models"]) == {"initial", "joint", "physical"}
    assert all(row["decision_count"] == 522 for row in fixed["models"].values())
    assert fixed["comparisons"]["joint_vs_physical"]["changed_hard_choices"] == 13
    interventions = read(audit, "INTERVENTIONS.json")
    assert sum(map(len, interventions["comparisons"].values())) == 6

    _, paired = verify_receipt_shards(audit, status["status"])
    evaluations = read(audit, "PAIRED_CLOSED_LOOP.json")
    assert len(evaluations) == len(paired) == 4
    for row in evaluations:
        saved = paired[(f"closed_loop/{row['condition']}", row["source"], 0)]
        assert row["trace"] == saved["detail_ref"] and (audit / row["trace"]).is_file()
        assert not row["success"] and not saved["success"] and row["first_hit_raw"] == -1
    assert all(row["executed_controls_exact"] for row in read(audit, "PAIRED_TRACE_CHECK.json"))
    print("FourRoom: 72 original receipts, two committed updates, and 4 paired evaluation receipts")


def main():
    for name, expected, mixed in (
        ("real_tree", {50: 0, 51: 0, 62: 0}, 0),
        ("reference_tree", {50: 4, 52: 3, 64: 2}, 2),
    ):
        tree = load(f"{name}/VALIDATION.json")
        assert (tree["roots"], tree["leaves"], tree["mixed_roots"]) == (3, 12, mixed)
        counts = {row["source"]: sum(sum(branch) for branch in row["success_by_first_second"])
                  for row in tree["by_source"]}
        assert counts == expected
        assert all(row["full300_control_repeat_xy_exact"] and row["full300_control_repeat_proprio_exact"]
                   for row in tree["repeat_checks"])
        print(f"{name}: observed successful leaves per source {counts}")

    fit = load("tree_fit/REPORT.json")
    assert fit["temperature"] == 768
    assert [case["mechanism"] for case in fit["conditions"]] == ["incremental", "joint"]
    for case in fit["conditions"]:
        assert case["optimizer_steps"] == 2 and case["fit_source_order"] == [50, 52]
        assert case["trainable_parameters"] == 49728
        assert all(row["physical_target_blocks"] == 94 for row in case["fit"])
        before, after = (case[when][0] for when in ("dev_before", "dev_after"))
        assert before["source"] == after["source"] == 64
        assert before["hard_policy_actual_cost"] == after["hard_policy_actual_cost"] == 1
        old, mixed = (row["gradient"]["later_decisions_at_first_edge_receipts"] for row in case["fit"])
        assert all(value["l2"] == 0 for value in old.values())
        assert all(mixed[key]["connected"] and mixed[key]["l2"] > 0
                   for key in ("root/1/arrival1", "root/1/arrival2"))
        print(f"{case['mechanism']}: dev expected failure {before['activity']:.6f} -> "
              f"{after['activity']:.6f}; hard failures both times")
    verify_current_activity()
    verify_full_fourroom()


if __name__ == "__main__":
    main()
