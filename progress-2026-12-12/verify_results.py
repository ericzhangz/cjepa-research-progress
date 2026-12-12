"""Check the compact publication with Python 3.10+ and no simulator."""
import csv
import json
from itertools import product
from math import fsum, isclose
from pathlib import Path

BASE = Path(__file__).resolve().parent
SUMMARY = BASE / "general_jepa/results/native_activity_response_20261212/learning/SUMMARY.json"
ARMS = ("shared", "query", "static", "shared_phys", "query_phys")
MODES = ("sample", "hard")


def table(name):
    with (BASE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def weighted(rows, key, weight):
    return fsum(float(r[key]) * int(r[weight]) for r in rows) / total(rows, weight)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks")
    summary = json.loads(SUMMARY.read_bytes())
    episodes = table("EPISODES.csv")
    training = table("UPDATES.csv")
    intervention = table("INTERVENTION.csv")
    sources = summary["sources"]
    assert sources == [25, 29, 30, 34]
    assert len(training) == 20 and len(episodes) == 40 and len(intervention) == 8
    assert total(episodes, "decisions") == summary["decisions"] == 799
    for arm in ARMS:
        steps = [s for s in training if s["arm"] == arm]
        log = summary["train"][arm]
        assert log["parameters"] == 62784 and log["steps"] == len(steps) == 4
        assert [int(s["step"]) for s in steps] == [1, 2, 3, 4]
        assert [int(s["round"]) for s in steps] == [1, 1, 2, 2]
        assert total(steps, "decisions") == log["counts"]["decisions"] == 1025
        assert total(steps, "active") == log["counts"]["active"] == 20
        assert sum(log["hits_by_round_source"].values()) == 8
        for s in steps:
            assert float(s["update_l2"]) > 0
            assert (float(s["activity_l2"]) == 0) == arm.endswith("_phys")
    for mode, arm in product(MODES, ARMS):
        rows = [r for r in episodes if (r["selection"], r["arm"]) == (mode, arm)]
        rows.sort(key=lambda r: int(r["source"]))
        assert [int(r["source"]) for r in rows] == sources
        log = summary[mode]["online"][arm]
        times = [int(r["first_hit_raw"]) for r in rows]
        assert times == summary[mode]["hits"][arm] == log["actual_first_hit"]
        for r, hit in zip(rows, times, strict=True):
            assert (hit > 0) == (r["success"] == "True")
            assert int(r["raw"]) == (hit if hit > 0 else 210)
        assert total(rows, "decisions") == log["decisions"]
        assert total(rows, "different_steps") == log["steps_different"]
        assert isclose(weighted(rows, "issued_mse", "complete"), log["actual_mse"], abs_tol=1e-10)
        assert isclose(weighted(rows, "probe_mse", "probes"), log["probed_mse"], abs_tol=1e-10)
    query = [r for r in episodes if r["arm"] == "query"]
    assert total(query, "common_steps") == 1549 and total(query, "different_steps") == 0
    for mode in MODES:
        rows = [r for r in intervention if r["selection"] == mode]
        assert sorted(int(r["source"]) for r in rows) == sources
        paired = summary[mode]["paired"]["initial_query"]
        assert total(rows, "decisions") == paired["n"]
        assert total(rows, "choice_changes") == paired["choice_changes"] == 0
        assert total(rows, "top_changes") == paired["top_changes"]
        assert isclose(weighted(rows, "mean_tv", "decisions"), paired["mean_tv"], abs_tol=1e-12)
        print(mode, {arm: summary[mode]["online"][arm]["success"] for arm in ARMS})
    assert total(intervention, "decisions") == 161
    print("20 updates, 40 formal loops, 799 decisions. Shared vs query: 1549 equal controls.")
    print("Same-weight intervention: 0/161 choices changed.")


if __name__ == "__main__":
    main()
