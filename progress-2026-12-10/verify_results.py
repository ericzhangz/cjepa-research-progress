"""Recount published activity results without a model or simulator."""

import json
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


if __name__ == "__main__":
    main()
