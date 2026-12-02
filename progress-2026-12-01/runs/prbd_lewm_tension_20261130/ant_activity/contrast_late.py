"""Fixed training-only affine partial regression for the Ant extension.

This is an analysis of a declared finite late feature family, not an oracle
conditional expectation, a new network, a gain fit, or a deployed readout.
The original registered analysis remains unchanged. An explicit optional CPU
audit additionally checks a new native-increment training responsibility; it
does not train the old model or overwrite the registered analysis output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
BUDGET = 350
RAW_ROOTS = (20, 115, 230)
PROBABILITIES = ("full", "no_prep", "swapped", "exact_late")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_rows(rows, protocol):
    fit_ids = set(protocol["fit_episode_ids"])
    dev_ids = set(protocol["development_episode_ids"])
    goals = sorted(protocol["goal_episode_ids"])
    require(fit_ids and dev_ids and not fit_ids & dev_ids, "Need disjoint fit/development source episodes")
    require(len(goals) == len(set(goals)) and goals, "Goal declarations must be distinct")
    require(int(protocol["declared_raw_budget"]) == BUDGET, "Activity budget differs from the locked 350 controls")
    seen, labels = set(), {}
    for row in rows:
        episode, goal, raw = (row[k] for k in ("episode", "goal_episode", "raw"))
        require(all(isinstance(x, int) and not isinstance(x, bool) for x in (episode, goal, raw)),
                "Episode, goal, and raw clock must be integers")
        require(episode in fit_ids | dev_ids and goal in goals and raw in RAW_ROOTS,
                "Row outside the declared episode/goal/read-root set")
        key = (episode, goal, raw)
        require(key not in seen, "Duplicate episode/goal/read-root row")
        seen.add(key)
        require(row["success"] in (0, 1, False, True), "Success must be the known binary whole-activity outcome")
        label_key = episode, goal
        if label_key in labels:
            require(labels[label_key] == row["success"], "Original activity outcome changed with query time")
        labels[label_key] = row["success"]
        for name in PROBABILITIES:
            value = row[name]
            require(np.isscalar(value) and np.isfinite(value) and 0 <= value <= 1,
                    name + " must be the original bounded probability")
        remaining = (BUDGET - raw) / BUDGET
        if "remaining" in row:
            require(np.isclose(row["remaining"], remaining, rtol=0, atol=1e-12),
                    "Remaining clock was reset or rescaled")
    included = sorted({row["episode"] for row in rows})
    require(set(included) & fit_ids and set(included) & dev_ids, "Need both fit and development rows")
    expected = {(goal, raw) for goal in goals for raw in RAW_ROOTS}
    for episode in included:
        actual = {(goal, raw) for ep, goal, raw in seen if ep == episode}
        require(actual == expected, "Each included source episode must retain the complete goal/read-root grid")
    return fit_ids, dev_ids, goals, included


def features(rows, goals):
    """Reference-goal coding removes the structural dummy/intercept redundancy."""
    return np.asarray([[1., row["no_prep"], (BUDGET - row["raw"]) / BUDGET,
                        *(float(row["goal_episode"] == goal) for goal in goals[1:])]
                       for row in rows], dtype=np.float64)


def minimum_norm_fit(x, targets):
    # Fixed numerical rank rule; no outcome-dependent feature or ridge selection.
    relative_cutoff = float(np.finfo(np.float64).eps * max(x.shape))
    coefficients, _, rank, singular = np.linalg.lstsq(x, targets, rcond=relative_cutoff)
    return coefficients, dict(method="float64 SVD least squares; minimum Euclidean coefficient norm",
        rows=x.shape[0], columns=x.shape[1], rank=int(rank), nullity=x.shape[1]-int(rank),
        relative_rank_cutoff=relative_cutoff, singular_values=singular.tolist(),
        retained_condition_number=float(singular[0] / singular[rank-1]) if rank else None,
        empirical_null_directions="discarded by SVD; equivalent reduced row-space fit",
        train_normal_equation_max_abs=float(np.max(np.abs(x.T @ (x @ coefficients - targets)))))


def summarize(rows, y, d, late, projected_d):
    residual_y, residual_d = y - late, d - projected_d
    unit = late + residual_d  # Direction and coefficient are fixed at +1.
    cross = float(np.mean(residual_y * residual_d))
    energy = float(np.mean(residual_d ** 2))
    late_risk, unit_risk = float(np.mean(residual_y ** 2)), float(np.mean((y - unit) ** 2))
    improvement = late_risk - unit_risk
    require(np.isclose(improvement, 2*cross-energy, rtol=1e-10, atol=1e-12),
            "Unit-increment squared-risk identity failed")
    bounded = {name: float(np.mean([(row[name]-row["success"])**2 for row in rows]))
               for name in PROBABILITIES}
    def prediction_range(values):
        return dict(min=float(values.min()), max=float(values.max()),
                    outside_probability_interval=int(np.sum((values < 0) | (values > 1))))
    return dict(rows=len(rows), independent_source_episodes=len({r["episode"] for r in rows}),
        distinct_activity_labels=len({(r["episode"], r["goal_episode"]) for r in rows}),
        bounded_original_probability_brier=bounded,
        raw_no_prep_minus_full_brier=bounded["no_prep"]-bounded["full"],
        raw_swapped_minus_full_brier=bounded["swapped"]-bounded["full"],
        raw_exact_late_minus_full_brier=bounded["exact_late"]-bounded["full"],
        exact_late_max_abs_probability_difference=max(abs(r["full"]-r["exact_late"]) for r in rows),
        double_residual_inner_product=cross, residual_increment_square=energy,
        unit_increment=1., unit_increment_calibrated_risk_improvement=improvement,
        unit_increment_identity_2cross_minus_square=2*cross-energy,
        unclipped_linear_brier=dict(late=late_risk, late_plus_unit_residual_increment=unit_risk),
        unclipped_linear_prediction_ranges=dict(late=prediction_range(late),
                                               late_plus_unit_residual_increment=prediction_range(unit)))


def analyze(rows, protocol):
    fit_ids, dev_ids, goals, included = validate_rows(rows, protocol)
    rows = sorted(rows, key=lambda r: (r["episode"], r["goal_episode"], r["raw"]))
    fit_mask = np.asarray([row["episode"] in fit_ids for row in rows])
    x = features(rows, goals)
    y = np.asarray([row["success"] for row in rows], dtype=np.float64)
    d = np.asarray([row["full"]-row["no_prep"] for row in rows], dtype=np.float64)
    coefficients, fitting = minimum_norm_fit(x[fit_mask], np.column_stack((y[fit_mask], d[fit_mask])))
    predictions = x @ coefficients
    late, projected_d = predictions[:, 0], predictions[:, 1]
    def selected(mask):
        indices = np.flatnonzero(mask)
        return summarize([rows[i] for i in indices], y[indices], d[indices], late[indices], projected_d[indices])
    by_episode = {str(episode): selected(np.asarray([r["episode"] == episode for r in rows]))
                  for episode in included if episode in dev_ids}
    split_counts = {}
    for name, ids in (("fit", fit_ids), ("development", dev_ids)):
        label_map = {(r["episode"], r["goal_episode"]): int(r["success"]) for r in rows if r["episode"] in ids}
        split_counts[name] = dict(source_episodes=len({ep for ep, _ in label_map}),
            activity_pairs=len(label_map), positive=sum(label_map.values()), negative=len(label_map)-sum(label_map.values()))
    return dict(schema="ant_fixed_finite_late_contrast_v1", budget_raw=BUDGET, raw_roots=list(RAW_ROOTS),
        fit_episode_ids=sorted(fit_ids & set(included)), development_episode_ids=sorted(dev_ids & set(included)),
        missing_declared_episode_ids=sorted((fit_ids | dev_ids)-set(included)),
        independent_unit="original source episode; roots and goals share the same physical history",
        feature_names=["intercept", "no_prep_probability", "remaining_fraction",
                       *(f"goal_{goal}_intercept" for goal in goals[1:])], reference_goal=goals[0],
        fitting=fitting, coefficients=dict(success=coefficients[:, 0].tolist(),
                                          full_minus_no_prep=coefficients[:, 1].tolist()),
        activity_label_counts=split_counts, training_descriptive=selected(fit_mask),
        development=selected(~fit_mask), development_by_episode=by_episode,
        development_uncertainty=dict(independent_episodes=len(by_episode),
            episode_unit_improvements={ep: result["unit_increment_calibrated_risk_improvement"]
                                       for ep, result in by_episode.items()},
            confidence_interval=None,
            reason="Descriptive independent-episode results only; two development histories cannot support a reliable normal/row-IID interval. No development fitting or gain selection."),
        semantics=[
            "Positive improvement means lower squared risk after adding the fixed +1 residual increment.",
            "The affine late and augmented readings are NOT clipped. Their linear Brier is the same quadratic formula, but values outside [0,1] are not bounded probability forecasts.",
            "Original sigmoid probability Brier values are listed separately; model weights and native readouts are unchanged.",
            "Both nuisance projections use fit episodes only. Training residual statistics are descriptive, not independent validation of the fitted native model.",
            "This finite feature family does not exhaust history, image, action, or goal-conditioned late functions. A residual contrast is not an information advantage over the full Late sigma-field.",
            "Exact late reprocessing retains all original raw evidence and repeats the same computation; matching predictions establish scheduling equivalence, not early information superiority.",
            "Rows use the fixed behavior-response law. This analysis neither identifies unexecuted actions nor changes the task label or selection criterion."])


def native_innovation_training_loss(prediction, baseline_prediction, outcome, late_mean, *, reduction="mean"):
    """Train the actual native increment against a frozen late residual target.

    D = prediction - stopgrad(baseline_prediction), target = stopgrad(Y-m_L).
    The single loss is (D-target)^2, NOT ((D-E[D|L])-target)^2. For exact m_L,
    its population risk is the profiled innovation risk plus E[E[D|L]^2],
    removing the otherwise unpenalized L-measurable additive gauge.

    Inputs must have identical shape. The gradient flows only through the
    actual native prediction; this function adds no network, projector, gain
    fit, or deployment correction. Nuisance means must be fitted on other
    physical episodes. Finite nuisance misspecification is not corrected here.
    """
    import torch
    if not isinstance(prediction, torch.Tensor) or not prediction.is_floating_point():
        raise TypeError("prediction must be a floating native Torch tensor")
    fixed = [torch.as_tensor(value, dtype=prediction.dtype, device=prediction.device).detach()
             for value in (baseline_prediction, outcome, late_mean)]
    if any(value.shape != prediction.shape for value in fixed):
        raise ValueError("Native prediction, baseline, outcome and late mean must have identical shape")
    if not all(bool(torch.isfinite(value).all()) for value in (prediction, *fixed)):
        raise ValueError("Innovation loss inputs must be finite")
    baseline, y, nuisance = fixed
    loss = ((prediction-baseline)-(y-nuisance)).square()
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    raise ValueError("reduction must be mean or none")


def analyze_innovation_training(rows, protocol):
    """CPU audit of a NEW responsibility using OLD, unchanged model readings."""
    import torch
    fit_ids, dev_ids, goals, included = validate_rows(rows, protocol)
    rows = sorted(rows, key=lambda r: (r["episode"], r["goal_episode"], r["raw"]))
    episode = np.asarray([row["episode"] for row in rows])
    fit_mask = np.asarray([value in fit_ids for value in episode])
    observed_fit_ids = sorted(set(episode[fit_mask].tolist()))
    require(len(observed_fit_ids) >= 2, "Episode cross-fitting needs at least two fit histories")
    x = features(rows, goals)
    y = np.asarray([row["success"] for row in rows], dtype=np.float64)
    full = np.asarray([row["full"] for row in rows], dtype=np.float64)
    zero = np.asarray([row["no_prep"] for row in rows], dtype=np.float64)
    d = full-zero
    targets = np.column_stack((y, d))
    nuisance = np.empty((len(rows), 2), dtype=np.float64)
    source_ids = [None]*len(rows)
    folds = []
    for held_episode in observed_fit_ids:
        held = episode == held_episode
        train = fit_mask & ~held
        beta, info = minimum_norm_fit(x[train], targets[train])
        nuisance[held] = x[held] @ beta
        trained_on = sorted(set(episode[train].tolist()))
        require(held_episode not in trained_on and not set(trained_on) & dev_ids,
                "Nuisance training leaked its held source episode or development data")
        for index in np.flatnonzero(held):
            source_ids[index] = trained_on
        folds.append(dict(held_source_episode=held_episode, fitted_source_episodes=trained_on,
            fitting=info, coefficients_success=beta[:, 0].tolist(), coefficients_increment=beta[:, 1].tolist()))
    beta, full_fit = minimum_norm_fit(x[fit_mask], targets[fit_mask])
    nuisance[~fit_mask] = x[~fit_mask] @ beta
    for index in np.flatnonzero(~fit_mask):
        source_ids[index] = observed_fit_ids
    late, projected_d = nuisance[:, 0], nuisance[:, 1]
    loss = native_innovation_training_loss(torch.from_numpy(full), torch.from_numpy(zero),
        torch.from_numpy(y), torch.from_numpy(late), reduction="none").numpy()
    e = y-late
    residual_d = d-projected_d
    profile_loss = (e-residual_d)**2
    gauge_energy = projected_d**2
    nuisance_cross = -2*projected_d*(e-residual_d)
    require(np.allclose(loss, profile_loss+gauge_energy+nuisance_cross, rtol=1e-10, atol=1e-12),
            "Empirical profile/gauge/nuisance-remainder identity failed")
    row_results = []
    for i, row in enumerate(rows):
        row_results.append(dict(episode=row["episode"], goal_episode=row["goal_episode"], raw=row["raw"],
            split="fit_episode_crossfit" if fit_mask[i] else "development_fit_nuisance_only",
            success=int(y[i]), nuisance_fitted_source_episodes=source_ids[i],
            probability_full=float(full[i]), probability_no_prep=float(zero[i]),
            native_increment=float(d[i]), fixed_unit_increment=1., late_mean=float(late[i]),
            late_projected_increment=float(projected_d[i]), residual_target=float(e[i]),
            native_innovation_training_loss=float(loss[i]), zero_increment_loss=float(e[i]**2),
            zero_minus_native_unit_loss=float(e[i]**2-loss[i]), profile_loss=float(profile_loss[i]),
            gauge_energy=float(gauge_energy[i]), finite_nuisance_cross_remainder=float(nuisance_cross[i])))

    def selected(mask):
        indices = np.flatnonzero(mask)
        result = dict(rows=len(indices), independent_source_episodes=len(set(episode[indices].tolist())),
            fixed_unit_increment=1.,
            zero_increment_loss=float(np.mean(e[indices]**2)),
            unchanged_native_increment_training_loss=float(np.mean(loss[indices])),
            zero_minus_unchanged_native_unit_loss=float(np.mean(e[indices]**2-loss[indices])),
            profiled_loss=float(np.mean(profile_loss[indices])), gauge_energy=float(np.mean(gauge_energy[indices])),
            finite_nuisance_cross_remainder=float(np.mean(nuisance_cross[indices])),
            decomposition_max_abs_error=float(np.max(np.abs(loss[indices]-profile_loss[indices]
                                                         -gauge_energy[indices]-nuisance_cross[indices]))),
            late_mean_range=[float(late[indices].min()), float(late[indices].max())],
            native_calibrated_reading_range=[float((late+d)[indices].min()), float((late+d)[indices].max())],
            unchanged_native_probability_brier=dict(full=float(np.mean((full[indices]-y[indices])**2)),
                                                   no_prep=float(np.mean((zero[indices]-y[indices])**2))))
        result["nuisance_fit_source_episodes"] = {str(ep): source_ids[next(i for i in indices if episode[i]==ep)]
                                                   for ep in sorted(set(episode[indices].tolist()))}
        return result

    report = dict(schema="ant_native_innovation_training_responsibility_audit_v1",
        loss="mean(((native_full-stopgrad(native_zero))-(stopgrad(Y)-stopgrad(m_L_hat)))^2)",
        population_identity="if m_L_hat=m_L: loss=profiled_innovation_risk+E[E[D|L]^2]",
        empirical_identity="loss=profile_loss+mean(d_hat^2)-2*mean(d_hat*((Y-m_hat)-(D-d_hat)))",
        loss_uses_projected_increment=False, gain_fitted=False, native_models_retrained=False,
        crossfit_scope="nuisance regression only; historical native readings were fitted on all original fit episodes",
        gpu_used=False, environments_used=False,
        feature_names=["intercept", "no_prep_probability", "remaining_fraction",
                       *(f"goal_{goal}_intercept" for goal in goals[1:])],
        fit_nuisance_folds=folds, development_nuisance=dict(fitted_source_episodes=observed_fit_ids,
            fitting=full_fit, coefficients_success=beta[:, 0].tolist(), coefficients_increment=beta[:, 1].tolist()),
        training_episode_crossfit=selected(fit_mask), development=selected(~fit_mask),
        development_by_episode={str(ep): selected(episode==ep) for ep in sorted(set(episode[~fit_mask].tolist()))},
        development_by_raw={str(raw): selected((~fit_mask) & np.asarray([r["raw"]==raw for r in rows]))
                            for raw in RAW_ROOTS},
        limitations=[
            "This audits a new differentiable training responsibility on existing fixed-unit native increments. No model was trained with it; these are not its training results.",
            "Only the nuisance fits are leave-one-physical-fit-episode-out. The historical native weights producing c0/D already used all fit labels, so fit OOF numbers are not independent neural-model validation.",
            "Development nuisance uses fit episodes only; development outcomes never fit nuisance or a gain. There are only two heldout physical histories.",
            "Finite late misspecification can still reward an L-measurable increment. Episode cross-fitting removes direct nuisance label reuse, not approximation error or native training adaptivity.",
            "The projected increment d_hat is used only to audit the gauge decomposition. It is not subtracted in the native training loss, and its finite-data cross remainder is reported rather than assumed zero.",
            "Nuisance affine readings are not clipped or silently called bounded probabilities. Actual native sigmoid Brier values remain separate.",
            "The residual objective targets absolute original activity Y, not just action differences. The behavior-law and unexecuted-action identifiability limits are unchanged.",
            "Learning the native increment does not itself calibrate the zero-write deployment baseline. Baseline calibration and actual native risk remain separate responsibilities."])
    return report, row_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"extension_learning/factual_rows.jsonl")
    parser.add_argument("--protocol", type=Path, default=HERE/"extension_protocol.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--training-responsibility-audit", action="store_true",
                        help="Audit the new native residual loss without changing the old registered analysis")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if args.training_responsibility_audit:
        report, row_results = analyze_innovation_training(rows, protocol)
        output = args.output or HERE/"extension_learning/innovation_training_audit.json"
        rows_output = output.with_name(output.stem+"_rows.jsonl")
        rows_output.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in row_results), encoding="utf-8")
        report["row_output"] = str(rows_output.resolve())
    else:
        report = analyze(rows, protocol)
        output = args.output or HERE/"extension_learning/late_contrast.json"
    report["input"] = str(args.input.resolve())
    report["protocol"] = str(args.protocol.resolve())
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    if args.training_responsibility_audit:
        console = dict(output=str(output.resolve()), development=report["development"],
                       development_by_episode=report["development_by_episode"])
    else:
        console = dict(output=str(output.resolve()), fitting=report["fitting"],
                       development=report["development"], development_by_episode=report["development_by_episode"])
    print(json.dumps(console, allow_nan=False))


if __name__ == "__main__":
    main()
