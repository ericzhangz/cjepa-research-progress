"""Metrics for one fixed PushT candidate pool after a shared real prefix.

This is a scorer, not a simulator or a completed official planning experiment.
Each row's candidates must already have been evaluated from the same complete
physical state, using the versioned environment's actual success predicate.
No unique physical best candidate is assumed. Query-time full replay may be an
exactly equivalent control; differences are never manufactured by this scorer.
"""
import json
import numpy as np


def score_fixed_pool(predicted_costs, physical_success, prefix_success):
    truth = np.asarray(physical_success)
    completed = np.asarray(prefix_success)
    if truth.dtype != np.bool_ or truth.ndim != 2 or min(truth.shape) < 1:
        raise ValueError("Require actual boolean [roots,candidates] success labels")
    if completed.dtype != np.bool_ or completed.shape != (truth.shape[0],):
        raise ValueError("Require the official success flag for each shared prefix")
    if not predicted_costs:
        raise ValueError("No candidate scorers supplied")
    active = ~completed
    any_success = truth.any(1) & active
    mixed = any_success & ~truth.all(1)
    result = dict(initial_roots=len(truth), reached_second_plan=int(active.sum()),
                  already_successful_prefixes=int(completed.sum()),
                  roots_with_any_successful_candidate=int(any_success.sum()),
                  roots_with_both_success_and_failure=int(mixed.sum()),
                  mixed_fraction_of_all=float(mixed.mean()),
                  mixed_fraction_of_second_plans=float(mixed.sum()/active.sum()) if active.any() else None,
                  methods={}, scope="fixed-prefix candidate decision; not independent full-episode success rate")
    for name, costs in predicted_costs.items():
        costs = np.asarray(costs)
        if costs.shape != truth.shape or not np.isfinite(costs[active]).all():
            raise ValueError("Every method must score the same complete finite candidate tensor")
        selected = np.full(len(truth), -1, dtype=int)
        selected[active] = np.argmin(costs[active], axis=1)
        won = np.zeros(len(truth), dtype=bool)
        won[active] = truth[np.flatnonzero(active), selected[active]]
        missed = mixed & ~won
        tie_ambiguity = []
        for i in np.flatnonzero(active):
            tied_truth = truth[i, costs[i] == costs[i].min()]
            tie_ambiguity.append(bool(tied_truth.any() and not tied_truth.all()))
        result["methods"][name] = dict(
            selected_indices=selected.tolist(), successful_selected_candidates=int(won.sum()),
            missed_available_successes=int(missed.sum()),
            missed_fraction_among_mixed=float(missed.sum()/mixed.sum()) if mixed.any() else None,
            missed_fraction_among_any_success=float(missed.sum()/any_success.sum()) if any_success.any() else None,
            exact_predicted_ties_with_mixed_truth=int(sum(tie_ambiguity)),
            tie_rule="first minimal predicted cost, matching array argmin; all physical successes accepted")
    return result


def self_check():
    # Numerical implementation examples, not generated physical task data.
    truth = np.array([[False, True, True], [True, True, True],
                      [False, False, False], [True, False, False]])
    prefix = np.array([False, False, False, True])
    good = np.array([[2., 1., 0.], [0., 1., 2.], [0., 1., 2.], [0., 0., 0.]])
    bad = good.copy(); bad[0] = [0., 1., 2.]
    scored = score_fixed_pool({"either_success_is_correct": good, "miss": bad,
                               "deferred_exact_replay": good.copy()}, truth, prefix)
    assert scored["reached_second_plan"] == 3
    assert scored["roots_with_both_success_and_failure"] == 1
    assert scored["methods"]["either_success_is_correct"]["missed_available_successes"] == 0
    assert scored["methods"]["miss"]["missed_available_successes"] == 1
    assert scored["methods"]["either_success_is_correct"] == scored["methods"]["deferred_exact_replay"]
    return scored


if __name__ == "__main__":
    print(json.dumps(self_check(), indent=2))
