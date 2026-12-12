"""Exact decomposition of the already recorded AntMaze B -> A soft risk difference."""
from math import exp, fsum
from pathlib import Path
import json

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / "dual_clock_20261210"


def read(name):
    return json.loads((SRC / name).read_text(encoding="utf-8"))


def soft(s):
    z = [exp((min(s)-x)/256.) for x in s]
    return [x/fsum(z) for x in z]


def arm(name):
    a = read(name + "_learning.json")
    assert a["temperature"] == 256
    return {(r["source"], r["history"]): r for r in a["final_eval"]["dev"]}


def main():
    task, phys = arm("dual_task"), arm("dual_physical")
    groups, records = [], []
    for data in read("ANT_FINAL_CANDIDATE_DISTANCES.json")["rows"]:
        key = data["source"], data["history"]
        a, b = task[key], phys[key]
        y = [1-int(s) for s in data["actual_hits"]]
        assert y == a["truth"] == b["truth"] and y.count(0) == 1
        c = y.index(0)
        assert a["scores"] == list(map(min, data["predicted_squared_distances"]))
        truth = list(map(min, data["real_squared_distances"]))
        scores = {"B": b["scores"], "A": a["scores"], "real": truth}
        q = {n: soft(s) for n, s in scores.items()}
        risks = {k: 1.-p[c] for k, p in q.items()}
        for source, name in ((a, "A"), (b, "B")):
            assert abs(source["activity"]-risks[name]) < 1e-6
        delta = 0.
        for f in range(8):
            if f == c:
                continue
            gap = {name: s[f]-s[c] for name, s in scores.items()}
            err = abs(gap["A"]-gap["real"])-abs(gap["B"]-gap["real"])
            diff = q["A"][f]*q["B"][c]-q["B"][f]*q["A"][c]
            assert diff*(gap["A"]-gap["B"]) < 0 or (diff == 0 and gap["A"] == gap["B"])
            delta += diff
            records.append(dict(root=key, failure=f, success=c, gaps=gap,
                                absolute_gap_error_change=err, risk_change=diff))
        assert abs(delta-(risks["A"]-risks["B"])) < 1e-14
        groups.append(dict(root=key, risks=risks, delta=delta, best={k: s.index(min(s)) for k,s in scores.items()}))
    assert len(groups) == 4 and len(records) == 28
    def sign(n):
        return "lower" if n < 0 else "higher" if n > 0 else "same"
    partition = {}
    for r in records:
        label = "risk_"+sign(r["risk_change"])+"__gap_error_"+sign(r["absolute_gap_error_change"])
        group = partition.setdefault(label, dict(pairs=0, panel_contribution=0.))
        group["pairs"] += 1
        group["panel_contribution"] += r["risk_change"]/4
    mean = {k: fsum(r["risks"][k] for r in groups)/4 for k in scores}
    assert abs(fsum(r["panel_contribution"] for r in partition.values())-(mean["A"]-mean["B"])) < 1e-14
    print(mean, partition)
    (OUT / "FIXED_GAPS.json").write_text(json.dumps(dict(mean=mean, partition=partition,
        roots=groups, pairs=records), allow_nan=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
