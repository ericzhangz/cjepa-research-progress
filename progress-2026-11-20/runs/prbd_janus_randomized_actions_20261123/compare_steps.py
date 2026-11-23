"""Descriptive matched-root contrast between the follow-up joint arm and the two original arms."""
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
read = lambda name: json.loads((here / name).read_text(encoding="utf-8"))
original = read("rows.json")
joint = read("joint_rows.json")
draw = np.random.default_rng(6112303).integers(0, 32, (10000, 32))
out = {}
for arm in ("reader", "frozen"):
    baseline = [r for r in original if r["arm"] == arm]
    assert len(joint) == len(baseline) == 32
    assert [(r["root"],r["north"]) for r in joint] == [(r["root"],r["north"]) for r in baseline]
    diff = np.array([r["gain"]["all"] for r in joint])-np.array([r["gain"]["all"] for r in baseline])
    out[arm] = {"joint_minus_arm":diff.mean(0).tolist(),
                "pointwise_paired_95":np.quantile(diff[draw].mean(1), [.025,.975],axis=0).tolist()}
(here/"matched_step_gain.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
