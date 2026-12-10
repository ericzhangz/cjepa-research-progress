"""Attribute one FourRoom update on the two locked factual trajectories."""

from __future__ import annotations

import torch

from general_jepa.fourroom_full_activity import _score_paths
from general_jepa.stateful_jepa import HiddenState


SOURCES = (7, 11)


def _query_metrics(model, states, decision, goal):
    candidates = decision["candidates"].to(goal)
    probes = decision["probe_indices"].to(device=goal.device)
    truth = decision["probe_observations"].to(goal)
    true_scores = _score_paths(truth, goal)
    i, j = torch.triu_indices(len(candidates), len(candidates), offset=1, device=goal.device)
    arms = {}
    for name, state in states.items():
        if not torch.equal(state.anchor, states["full"].anchor):
            raise AssertionError("Intervention changed the true observation at a planning point")
        predicted = model.rollout(state, candidates[None], goal)[0]
        scores = _score_paths(predicted, goal)
        if not bool(predicted.isfinite().all() and scores.isfinite().all()):
            raise FloatingPointError(f"Nonfinite private trajectory in {name}")
        margins = scores[i] - scores[j]
        if name == "full":
            factual_margins = margins
            factual_choice = int(scores.argmin())
        rank = scores.argsort(stable=True).tolist()
        probe_mse = (predicted[probes] - truth).square().mean(-1)
        arms[name] = dict(scores=scores.tolist(), centered_scores=(scores - scores.mean()).tolist(),
                          pairwise_margins=margins.tolist(), pairwise_change_vs_full=(margins - factual_margins).tolist(),
                          changed_pairs_vs_full=int((margins.sign() != factual_margins.sign()).sum()),
                          hard_choice=rank[0], changed_choice_vs_full=rank[0] != factual_choice, rank=rank,
                          probe_prediction_mse_by_block=probe_mse.tolist())
    return dict(decision_raw=int(decision["raw_start"]), completed_facts=int(decision["block_index"]),
                original_native_index=int(decision["native_index"]), original_sampled_index=int(decision["selected_index"]),
                original_sampled_probability=float(decision["selected_probability"]),
                pairs=list(zip(i.tolist(), j.tolist())), probe_indices=probes.tolist(),
                probe_true_scores=true_scores.tolist(), arms=arms)


def _source_interventions(model, episode, donor_goal):
    choices = [decision for decision in episode["decisions"] if decision["block_index"] >= 2]
    if len(choices) < 3:
        raise ValueError("Each locked trajectory must contain three eligible planning points")
    queries = {int(decision["block_index"]): (label, decision) for label, decision in
               zip(("early", "mid", "late"), (choices[0], choices[len(choices) // 2], choices[-1]), strict=True)}
    event = min(queries) - 1
    prefix = episode["blocks"][:max(queries)]
    if len(prefix) != max(queries) or any(block["observed"] is None for block in prefix):
        raise ValueError("All planning queries must follow complete factual blocks")

    initial = episode["initial_anchor"].to(model.roles)[None]
    goal = episode["goal"].to(initial)[None]
    donor_goal = donor_goal.to(initial)[None]
    states = {"full": model.initial(initial), "mismatched_goal": model.initial(initial)}
    records = {}
    event_writes = {}
    for index, block in enumerate(prefix):
        action = block["action"].to(initial)[None]
        observed = block["observed"].to(initial)[None]
        if index == event:
            # Both ablations alter this one receipt's internal state and keep the real fact.
            states["reset_hidden"] = model.initial(states["full"].anchor)
        for name, state in states.items():
            active_goal = donor_goal if name == "mismatched_goal" and index < event else goal
            pending = model.prior(state, action, active_goal)
            states[name] = model.receive(pending, observed)
            if index == event and name in {"full", "mismatched_goal"}:
                event_writes[name] = states[name].hidden - pending.hidden.detach()
                if name == "full":
                    omitted = HiddenState(pending.hidden.detach(), observed)
        if index == event:
            states["omit_receipt_correction"] = omitted
        if index + 1 in queries:
            label, decision = queries[index + 1]
            records[label] = _query_metrics(model, states, decision, goal)
            records[label]["receipts_after_intervention"] = index - event
    return dict(intervention_receipt_raw=int(prefix[event]["raw_end"]),
                full_receipt_write_l2=float(event_writes["full"].norm()),
                mismatched_goal_receipt_write_l2=float(event_writes["mismatched_goal"].norm()),
                preparation_change_in_receipt_write_l2=float((event_writes["full"] - event_writes["mismatched_goal"]).norm()),
                identical_preparation_goals=torch.equal(goal, donor_goal), queries=records)


@torch.no_grad()
def first_update_interventions(model, episodes):
    """Replay each locked source once for a checkpoint in evaluation mode."""
    if model.training or model.mechanism != "incremental":
        raise ValueError("Use the incremental checkpoint in evaluation mode")
    records = {}
    for source, donor in (SOURCES, SOURCES[::-1]):
        episode = episodes[source]
        if (episode["source"], episode["repeat"], episode["timing"]) != (source, 0, "early"):
            raise ValueError("Use the logged round-one early trajectory at repeat zero")
        records[source] = _source_interventions(model, episode, episodes[donor]["goal"])
        records[source]["donor_source"] = donor
    return dict(queries="First, floor(len/2), and last saved planning points with at least two receipts",
                intervention="Intervene on the state entering the receipt immediately before the early query. "
                             "Continue all arms with the true goal, actions and observations through later queries.",
                scope="Replay on two fitted-source histories. True probe scores cover only the physically executed "
                      "candidate plans at the logged horizon. Hard choices on these menus are comparisons at fixed facts.",
                records=records)


def compare_interventions(before, joint, physical):
    """Calculate the two matched checkpoint changes and their activity contrast."""
    comparisons = {}
    for source in SOURCES:
        comparisons[source] = {}
        grids = [report["records"][source]["queries"] for report in (before, joint, physical)]
        for label, initial in grids[0].items():
            changed, grounded = (grid[label] for grid in grids[1:])
            invariant_keys = ("decision_raw", "completed_facts", "pairs", "probe_indices", "probe_true_scores")
            if any(row[key] != initial[key] for row in (changed, grounded) for key in invariant_keys):
                raise ValueError("Checkpoint comparisons must use the same physical queries")
            differences = {}
            for arm in initial["arms"]:
                scores = [row["arms"][arm] for row in (initial, changed, grounded)]
                contrasts = {}
                for name, a, b in (("joint_minus_before", 1, 0), ("physical_minus_before", 2, 0),
                                   ("joint_minus_physical", 1, 2)):
                    contrasts[name] = {
                        key: [new - old for new, old in zip(scores[a][key], scores[b][key], strict=True)]
                        for key in ("centered_scores", "pairwise_margins", "pairwise_change_vs_full")}
                    contrasts[name]["changed_hard_choice"] = scores[a]["hard_choice"] != scores[b]["hard_choice"]
                differences[arm] = contrasts
            comparisons[source][label] = differences
    return comparisons
