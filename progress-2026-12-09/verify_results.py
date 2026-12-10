"""Recount published experiment results without opening a simulator or training a model."""

import json
from pathlib import Path


DATA = Path(__file__).resolve().parent / "general_jepa/results"
ANT = DATA / "ant_joint_predictive_20261209"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(rows, control):
    contrast = [int(r["selected_hit"]["C"]) - int(r["selected_hit"][control]) for r in rows]
    return contrast.count(1), contrast.count(-1), contrast.count(0)


def verify_first_fit():
    run = ANT / "fit_full_pass"
    protocol = load(run / "PROTOCOL.json")
    fit = load(run / "FIT.json")
    log = [json.loads(line) for line in (run / "TRAIN.jsonl").read_text(encoding="utf-8").splitlines()]
    assert log == fit["rows"]
    assert len(log) == len({(r["source"], r["menu"], r["goal_id"]) for r in log}) == protocol["expected_menus"] == 383
    assert sorted({r["source"] for r in log}) == protocol["fit_sources"]
    assert all(r["clip_applied"] for r in log)

    audit = load(run / "DEV_AUDIT/REPORT.json")
    rows = audit["rows"]
    decisive = [r for r in rows if any(r["truth"]) and not all(r["truth"])]
    original = [r for r in decisive if r["source"] == r["goal"]]
    assert len(rows) == len({(r["source"], r["history"], r["goal"]) for r in rows}) == 122
    assert (len(decisive), len(original)) == (56, 21)
    assert not ({r["source"] for r in rows} & set(protocol["fit_sources"]))
    assert all(r["shared_raw50_anchor_max_abs"] == 0 for r in rows)
    assert all(all(r["selected_hit"][arm] == r["truth"][index] for arm, index in r["chosen"].items())
               for r in rows)
    controls = ("B", "D_star", "root_u_reset", "preparation_goal_swap", "published")
    result = {arm: (sum(r["selected_hit"][arm] for r in decisive), sum(r["selected_hit"][arm] for r in original))
              for arm in ("C", *controls, "actual_path")}
    assert list(result.values()) == [(17, 6), (20, 9), (17, 6), (17, 6), (22, 9), (18, 8), (56, 21)], result
    assert [compare(decisive, arm)[:2] for arm in controls] == [(1, 4), (2, 2), (4, 4), (2, 7), (7, 8)]
    assert sum(r["chosen"]["C"] != r["chosen"]["preparation_goal_swap"] for r in decisive) == 19
    print("AntMaze first fit: 383 updates verified; development successes (all decisive, original goal):", result)


def main():
    raw = load(ANT / "audit_seed0/REPORT.json")
    rows = raw["rows"]
    assert len(rows) == len({(r["source"], r["history"], r["goal"]) for r in rows}) == 122
    decisive = [r for r in rows if any(r["truth"]) and not all(r["truth"])]
    original = [r for r in decisive if r["source"] == r["goal"]]
    assert (len(decisive), len(original), len({r["source"] for r in rows})) == (56, 21, 4)
    hits = {arm: sum(r["selected_hit"][arm] for r in decisive)
            for arm in ("A", "N", "B", "C", "D", "D_star", "published", "actual_path")}
    assert list(hits.values()) == [18, 22, 21, 16, 17, 20, 18, 56], hits
    assert compare(decisive, "B") == (0, 5, 51)
    assert compare(decisive, "D_star") == (0, 4, 52)
    assert sum(r["chosen"]["C"] != r["chosen"]["B"] for r in decisive) == 13
    assert sum(r["chosen"]["C"] != r["chosen"]["D_star"] for r in decisive) == 8
    assert all(all(r["selected_hit"][a] == r["truth"][i] for a, i in r["chosen"].items())
               for r in rows)

    gradient = load(ANT / "ACTIVITY_GRADIENT.json")
    parity = load(ANT / "TRAIN_ENTRY_PARITY.json")
    assert gradient["optimizer_steps"] == parity["optimizer_steps"] == 0
    assert gradient["score_gradient_max_abs_error"] == 0
    assert gradient["local_transfer"]["relative_error"] < 3e-7
    assert parity["native_scores_max_abs_vs_trace"] == parity["activity_parameter_l2_max_abs_vs_trace"] == 0

    pusht = load(DATA / "pusht_actual_activity_branches_20261209/manifest.json")
    assert len(pusht["roots"]) == pusht["menus"] == 36
    assert sum(r["complete_candidates"] for r in pusht["roots"]) == pusht["branches"] == 288
    assert [pusht["coverage"][c]["successes"] for c in ("nominal", "persistent_08", "axis_switch_30")] == [35, 22, 32]
    assert sum(r["final_count"] for r in pusht["roots"]) == 0

    room = load(DATA / "stateful_interference_20261209/fourroom/MANIFEST.json")
    assert len(room["rows"]) == 32
    assert sum(r["candidates"] for r in room["rows"]) == 256
    print("AntMaze success counts:", hits)
    print("Paired C/B and C/D_star:", compare(decisive, "B"), compare(decisive, "D_star"))
    print("Joint objective gradient/parity, 288 PushT and 256 FourRoom branches verified.")
    verify_first_fit()


if __name__ == "__main__":
    main()
