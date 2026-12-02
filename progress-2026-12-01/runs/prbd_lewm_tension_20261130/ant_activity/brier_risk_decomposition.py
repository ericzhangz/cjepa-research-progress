"""Exact empirical Brier decomposition using factual rows and the stdlib only."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from math import fsum, isfinite
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARMS = ("full", "no_prep", "swapped", "exact_late")
RAW_ROOTS = (20, 115, 230)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mean(values):
    return fsum(values) / len(values)


def rational_decomposition(probabilities, labels, baseline):
    """Independent exact arithmetic on the serialized decimal readings."""
    p = [Fraction(str(value)) for value in probabilities]
    y = [Fraction(int(value)) for value in labels]
    n = len(p)
    mp, my = sum(p) / n, sum(y) / n
    direct = sum((pi-yi)**2 - (baseline-yi)**2 for pi, yi in zip(p, y)) / n
    calibration = (mp-my)**2 - (baseline-my)**2
    variance = sum((pi-mp)**2 for pi in p) / n
    covariance_term = -2 * sum((pi-mp)*(yi-my) for pi, yi in zip(p, y)) / n
    require(direct == calibration + variance + covariance_term,
            "Independent rational Brier identity failed")
    return dict(direct=direct, calibration=calibration, variance=variance,
                covariance_term=covariance_term)


def decompose(probabilities, labels, baseline):
    b = float(baseline)
    mp, my = mean(probabilities), mean(labels)
    risk = mean([(p-y)**2 for p, y in zip(probabilities, labels)])
    constant_risk = mean([(b-y)**2 for y in labels])
    calibration = (mp-my)**2 - (b-my)**2
    variance = mean([(p-mp)**2 for p in probabilities])
    covariance = mean([(p-mp)*(y-my) for p, y in zip(probabilities, labels)])
    total = fsum((calibration, variance, -2*covariance))
    exact = rational_decomposition(probabilities, labels, baseline)
    difference = risk-constant_risk
    error = abs(difference-total)
    require(error < 1e-12 and abs(difference-float(exact["direct"])) < 1e-12,
            "Float result disagrees with independent exact-decimal calculation")
    return dict(mean_probability=mp, empirical_positive_fraction=my,
        brier=risk, training_prevalence_baseline_brier=constant_risk,
        risk_difference_prediction_minus_training_prevalence=difference,
        mean_calibration_difference=calibration, prediction_population_variance=variance,
        population_covariance_prediction_outcome=covariance,
        minus_twice_population_covariance=-2*covariance, decomposition_sum=total,
        floating_identity_absolute_error=error, independent_exact_decimal_identity=True,
        exact_decimal_risk_difference=str(exact["direct"]))


def arithmetic_self_check():
    # Independent hand-solvable fixture, including the covariance sign and /N.
    result = rational_decomposition([.2, .8], [0, 1], Fraction(1, 4))
    expected = dict(direct=Fraction(-109, 400), calibration=Fraction(-1, 16),
                    variance=Fraction(9, 100), covariance_term=Fraction(-3, 10))
    require(result == expected, "Hand-solvable covariance/sign fixture failed")
    numeric = decompose([.2, .8], [0, 1], Fraction(1, 4))
    return dict(passed=True, probabilities=[.2, .8], labels=[0, 1], baseline=.25,
                exact_terms={key: str(value) for key, value in expected.items()},
                floating_identity_absolute_error=numeric["floating_identity_absolute_error"])


def analyze(rows, protocol):
    fit_ids, dev_ids = set(protocol["fit_episode_ids"]), set(protocol["development_episode_ids"])
    goals = set(protocol["goal_episode_ids"])
    require(fit_ids and dev_ids and not fit_ids & dev_ids, "Fit/development source episodes overlap or are empty")
    require(protocol["declared_raw_budget"] == 350, "Unexpected activity budget")
    seen, activity_labels = set(), {}
    for row in rows:
        episode, goal, raw = (row[key] for key in ("episode", "goal_episode", "raw"))
        require(episode in fit_ids | dev_ids and goal in goals and raw in RAW_ROOTS,
                "Factual row outside the locked episode/goal/raw grid")
        key = episode, goal, raw
        require(key not in seen, "Duplicate factual row")
        seen.add(key)
        require(row["success"] in (False, True, 0, 1), "Missing/nonbinary original activity label")
        activity = episode, goal
        require(activity not in activity_labels or activity_labels[activity] == int(row["success"]),
                "Whole-activity success changes across read roots")
        activity_labels[activity] = int(row["success"])
        for arm in ARMS:
            p = row[arm]
            require(isinstance(p, (int, float)) and isfinite(p) and 0 <= p <= 1,
                    arm + " must be an original bounded probability")
    included = {row["episode"] for row in rows}
    require(included == fit_ids | dev_ids, "Fixed source episode set is incomplete or changed")
    for episode in included:
        require({(goal, raw) for ep, goal, raw in seen if ep == episode}
                == {(goal, raw) for goal in goals for raw in RAW_ROOTS},
                "Episode has missing goal/read-root rows")
    fit_labels = [y for (episode, _), y in activity_labels.items() if episode in fit_ids]
    baseline = Fraction(sum(fit_labels), len(fit_labels))
    fit_rows = [row for row in rows if row["episode"] in fit_ids]
    require(Fraction(sum(int(row["success"]) for row in fit_rows), len(fit_rows)) == baseline,
            "Row weighting changed the declared training activity prevalence")

    def panel(selected):
        labels = [int(row["success"]) for row in selected]
        return dict(rows=len(selected), source_episodes=len({r["episode"] for r in selected}),
            distinct_activity_pairs=len({(r["episode"], r["goal_episode"]) for r in selected}),
            positive_rows=sum(labels),
            arms={arm: decompose([row[arm] for row in selected], labels, baseline) for arm in ARMS})

    split_panels = {}
    for name, ids in (("fit", fit_ids), ("heldout_development", dev_ids)):
        selected = [row for row in rows if row["episode"] in ids]
        split_panels[name] = dict(overall=panel(selected),
            by_raw={str(raw): panel([row for row in selected if row["raw"] == raw]) for raw in RAW_ROOTS})
    by_heldout_episode = {}
    for episode in sorted(dev_ids):
        selected = [row for row in rows if row["episode"] == episode]
        by_heldout_episode[str(episode)] = dict(overall=panel(selected),
            by_raw={str(raw): panel([row for row in selected if row["raw"] == raw]) for raw in RAW_ROOTS})
    report = dict(schema="ant_factual_brier_decomposition_v1",
        formula="risk(p)-risk(b)=(mean(p)-mean(y))^2-(b-mean(y))^2+var_population(p)-2*cov_population(p,y)",
        sign="Negative risk difference favors the model over the fixed training-prevalence constant.",
        baseline=dict(source="unique fit episode/goal activity labels only; never heldout labels",
            training_positive_activity_pairs=sum(fit_labels), training_activity_pairs=len(fit_labels),
            exact_fraction=str(baseline), probability=float(baseline)),
        splits=split_panels, heldout_by_episode=by_heldout_episode,
        arithmetic_self_check=arithmetic_self_check(),
        limitations=[
            "This is an exact descriptive empirical risk decomposition, not a calibration or causal-effect theorem.",
            "Population variance/covariance divide by panel row count N, never N-1.",
            "Each source episode supplies one factual action trajectory. Goals and read roots do not create independent physical episodes.",
            "Only two source episodes are held out; per-episode/per-root results are descriptive and no row-IID confidence interval is justified.",
            "There is no outcome label for an unexecuted candidate q'. Goal swapping changes internal model computation, not physical action outcomes.",
            "The whole-activity label includes the recorded behavior after the 23-block query; it is not the true outcome of an arbitrary alternative controller.",
            "The constant b uses the fixed fit prevalence globally. Panel positive fractions are descriptive, never refitted baselines.",
            "No weights, gains, task criteria, targets, or neural models are fitted or changed by this script."])
    all_panels = [p for split in split_panels.values() for p in [split["overall"], *split["by_raw"].values()]]
    all_panels.extend(p for episode in by_heldout_episode.values()
                      for p in [episode["overall"], *episode["by_raw"].values()])
    report["independent_arithmetic_verification"] = dict(
        panel_arm_identities=len(all_panels)*len(ARMS), exact_decimal_identities_all_passed=True,
        max_floating_identity_absolute_error=max(a["floating_identity_absolute_error"]
            for p in all_panels for a in p["arms"].values()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"extension_learning/factual_rows.jsonl")
    parser.add_argument("--protocol", type=Path, default=HERE/"extension_protocol.json")
    parser.add_argument("--output", type=Path, default=HERE/"extension_learning/brier_risk_decomposition.json")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = analyze(rows, json.loads(args.protocol.read_text(encoding="utf-8")))
    report["input"] = str(args.input.resolve())
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(dict(output=str(args.output.resolve()), baseline=report["baseline"],
        arithmetic=report["independent_arithmetic_verification"],
        heldout_full={raw: panel["arms"]["full"] for raw, panel in report["splits"]["heldout_development"]["by_raw"].items()}), allow_nan=False))


if __name__ == "__main__":
    main()
