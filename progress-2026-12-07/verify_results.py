"""Recompute release outcome summaries from JSON/NPZ evidence without a simulator."""

from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np


RESULTS = Path(__file__).parent / "general_jepa/results/tension_standard_20261207"
PANELS = {
    "pusht/closed_loop": (768, 50, 10),
    "fourroom/closed_loop": (6, 210, 42),
    "fourroom_local_smoke": (28, 210, 42),
}


def check_episode(row, data, length, receipts, expected_updates=None):
    flags = data["success"]
    assert flags.shape == (length,) and flags.dtype == np.bool_
    assert row["steps"] == length and len(row["receipts"]) == receipts
    assert data["executed_raw"].shape == data["planned_raw"].shape == (length, 2)
    assert np.isfinite(data["executed_raw"]).all() and np.isfinite(data["states"]).all()
    assert data["work"].shape == (receipts + 1, 64) and np.isfinite(data["work"]).all()
    if expected_updates is not None:
        assert {p["iterations"] for p in row["plans"]} == {expected_updates}
    if length == 210:
        assert len(row["plans"]) == 22
    else:
        assert len(row["plans"]) == {5: 10, 15: 4, 25: 2}[row["h"]]
    hit = np.flatnonzero(flags)
    first = 0 if row["first_step"] == 0 else int(hit[0] + 1) if len(hit) else None
    final = bool(flags[-1])
    assert row["first_step"] == first
    assert row["first_hit"] == (first is not None)
    assert row["final_success"] == final
    if first is None:
        assert row["dwell_ratio_after_first"] is None
    else:
        assert abs(row["dwell_ratio_after_first"] - flags[max(0, first - 1):].mean()) < 1e-12


def check_summary(rows, text):
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["h"], row["arm"]].append(row)
    summary = json.loads(text)["summary"]
    assert set(by_arm) == {(line["h"], line["arm"]) for line in summary}
    for line in summary:
        subset = by_arm[line["h"], line["arm"]]
        n, first, final = len(subset), sum(r["first_hit"] for r in subset), sum(r["final_success"] for r in subset)
        assert (line["n"], line["first"], line["final"]) == (n, first, final)
        assert line["never_hit"] == n - first and line["hit_final_out"] == first - final
        dwell = [r["dwell_ratio_after_first"] for r in subset if r["first_hit"]]
        if dwell:
            assert abs(line["mean_dwell_given_hit"] - mean(dwell)) < 1e-12
        else:
            assert line["mean_dwell_given_hit"] is None


def main():
    with ZipFile(RESULTS / "CASE_TRACES.zip") as traces:
        for panel, (expected, length, receipts) in PANELS.items():
            prefix = panel + "/cases/"
            rows = []
            names = [name for name in traces.namelist() if name.startswith(prefix) and name.endswith(".json")]
            assert len(names) == expected
            for name in names:
                row = json.loads(traces.read(name))
                paired_name = name[:-5] + ".npz"
                assert panel + "/" + row["trace"] == paired_name
                with np.load(BytesIO(traces.read(paired_name)), allow_pickle=False) as data:
                    check_episode(row, data, length, receipts,
                                  15 if panel.startswith("pusht") else 20 if "local_smoke" in panel else None)
                rows.append(row)
            assert len({(r["h"], r["arm"], r["episode"]) for r in rows}) == expected
            summary_file = RESULTS / panel / "SUMMARY.json"
            if summary_file.exists():
                check_summary(rows, summary_file.read_text(encoding="utf-8"))
            print(panel, f"{len(rows)} complete and matched")


if __name__ == "__main__":
    main()
