"""Recount published AntMaze results without a model or simulator."""

import json
from pathlib import Path


RUN = Path(__file__).resolve().parent / "general_jepa/results/ant_incremental_20261210"


def load(path):
    return json.loads((RUN / path).read_text(encoding="utf-8"))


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


if __name__ == "__main__":
    main()
