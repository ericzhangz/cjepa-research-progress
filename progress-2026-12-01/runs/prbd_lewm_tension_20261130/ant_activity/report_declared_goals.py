"""Report factual and paired scores without treating repeated reads as new episodes."""
from collections import Counter
from pathlib import Path
import json
from statistics import mean
from statistics import median

from contrast_late import analyze


HERE = Path(__file__).resolve().parent
FOLDER = HERE / "extension_learning"


def summarize(rows):
    if not rows:
        return dict(reads=0)
    pairs = {(r["episode"], r["goal_episode"]):r["success"] for r in rows}
    scores = ("full", "no_prep", "swapped", "exact_late")
    return dict(reads=len(rows), physical_episodes=len({ep for ep, _ in pairs}),
        episode_goal_pairs=len(pairs), hit_pairs=sum(pairs.values()),
        brier={arm:mean((r[arm]-r["success"])**2 for r in rows) for arm in scores},
        physical_mse={arm:mean(r[arm+"_mse"] for r in rows) for arm in (*scores,"F0")},
        exact_late_delta=max(abs(r["full"]-r["exact_late"]) for r in rows))


def main():
    rows = [json.loads(s) for s in (FOLDER/"factual_rows.jsonl").read_text().splitlines()]
    spec = json.loads((HERE/"extension_protocol.json").read_text())
    result = analyze(rows, spec)
    (FOLDER/"late_contrast.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    dev = [r for r in rows if r["episode"] in set(spec["development_episode_ids"])]
    fit = [r for r in rows if r["episode"] in set(spec["fit_episode_ids"])]
    def settled(r):
        return r["first_hit"] is not None and r["first_hit"] <= r["raw"]
    final = dict(fit=summarize(fit), development=summarize(dev),
        dev_by_episode={i:summarize([r for r in dev if r["episode"] == i])
                        for i in spec["development_episode_ids"]},
        dev_hit_at_or_before_read=summarize([r for r in dev if settled(r)]),
        dev_no_hit_through_read=summarize([r for r in dev if not settled(r)]))
    # Per-goal prefix labels are the same at all three reads by construction.
    hits = Counter(r["goal_episode"] for r in fit if r["success"] and r["raw"] == 20)
    final["fit_goals_with_both_outcomes"] = sum(0 < hits[g] < final["fit"]["physical_episodes"]
                                                 for g in spec["goal_episode_ids"])
    prevalence = final["fit"]["hit_pairs"] / final["fit"]["episode_goal_pairs"]
    final["descriptive_constant_baseline"] = dict(fit_prevalence=prevalence,
        development_brier=mean((prevalence-r["success"])**2 for r in dev))
    received = [json.loads(s) for s in (FOLDER/"development/receptions.jsonl").read_text().splitlines()]
    effects = [abs(v) for pair in received for v in pair["two_image_score_interaction"]]
    final["development_reception"] = dict(paired_goal_reads=len(received),
        median_two_image_native_interaction=median(r["two_image_interaction"] for r in received),
        median_abs_two_image_score_interaction=median(effects),
        max_abs_two_image_score_interaction=max(effects))
    (FOLDER/"panel.json").write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(final))


if __name__ == "__main__":
    main()
