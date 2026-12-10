"""Same-weight preparation interventions on completed, factual FourRoom traces."""

from __future__ import annotations

from itertools import pairwise

import torch

from general_jepa.ant_hidden_policy import AntHiddenPolicy
from general_jepa.fourroom_full_activity import candidate_scores


def _replay(model, anchor, goal, preparation_goal, blocks):
    policy = AntHiddenPolicy(model)
    policy.reset(anchor, preparation_goal)
    for block in blocks[:-1]:
        policy.issue(block["action"].to(anchor)[None])
        policy.submit(block["observed"].to(anchor)[None])

    # Keep the goal at the measured receipt fixed across preparation histories.
    policy.goal = goal
    final = blocks[-1]
    observed = final["observed"].to(anchor)[None]
    policy.issue(final["action"].to(anchor)[None])
    pending = policy.pending
    policy.submit(observed)
    return policy.public, pending


def _fixed_innovation(model, anchor, factual, mismatched):
    innovation = anchor - factual.prediction
    writes = [model.fact_displacement(model.observation_jacobian(pending), innovation)
              for pending in (factual, mismatched)]
    diagnostics = torch.stack([innovation.norm(), writes[0].norm(), writes[1].norm(),
                               (writes[1] - writes[0]).norm()])
    if not diagnostics.isfinite().all():
        raise FloatingPointError("Nonfinite fixed-innovation intervention")
    return dict(zip(("innovation_l2", "factual_write_l2", "mismatched_write_l2", "write_difference_l2"),
                    diagnostics.tolist(), strict=True))


@torch.no_grad()
def preparation_interventions(model, episodes):
    """Evaluate an identical recorded query after alternate preparation or a hidden reset."""
    sources = sorted(episodes)
    if len(sources) < 2:
        raise ValueError("Preparation interventions require at least two development goals")
    if model.training or model.mechanism != "incremental":
        raise ValueError("Use the trained incremental model in evaluation mode")

    records = {}
    for source, donor in pairwise([*sources, sources[0]]):
        episode = episodes[source]
        if episode["timing"] != "early" or episode["selection"] != "hard":
            raise ValueError("Preparation interventions require saved early hard-choice traces")
        decision = next((row for row in episode["decisions"] if row["block_index"] >= 2), None)
        if decision is None:
            records[source] = dict(status="no_planning_query_after_two_facts", donor_source=donor)
            continue
        block_index = int(decision["block_index"])
        blocks = episode["blocks"][:block_index]
        if len(blocks) != block_index or any(block["observed"] is None for block in blocks):
            raise ValueError("A saved planning query must follow a complete factual prefix")

        anchor = episode["initial_anchor"].to(model.roles)[None]
        goal = episode["goal"].to(anchor)[None]
        donor_goal = episodes[donor]["goal"].to(goal)[None]
        factual, factual_pending = _replay(model, anchor, goal, goal, blocks)
        mismatched, mismatched_pending = _replay(model, anchor, goal, donor_goal, blocks)
        reset = model.initial(factual.anchor)
        if not torch.equal(factual.anchor, mismatched.anchor) or not torch.equal(factual.anchor, reset.anchor):
            raise AssertionError("Intervention must retain the committed physical anchor")

        candidates = decision["candidates"].to(anchor)
        scores_by_arm = {name: candidate_scores(model, state, candidates, goal).cpu()
                         for name, state in (("factual", factual), ("mismatched_goal", mismatched),
                                             ("reset_hidden", reset))}
        factual_scores = scores_by_arm["factual"]
        torch.testing.assert_close(factual_scores, decision["scores"].to(factual_scores), rtol=2e-5, atol=2e-5,
                                   msg="Factual intervention replay differs from the deployment trace")
        if int(factual_scores.argmin()) != int(decision["selected_index"]):
            raise AssertionError("Factual intervention replay changed the recorded hard selection")

        i, j = torch.triu_indices(len(candidates), len(candidates), offset=1)
        arms = {}
        factual_margins = factual_scores[i] - factual_scores[j]
        for name, scores in scores_by_arm.items():
            if not scores.isfinite().all():
                raise FloatingPointError(f"Nonfinite preparation intervention scores in {name}")
            rank = torch.argsort(scores, stable=True).tolist()
            margins = scores[i] - scores[j]
            arms[name] = dict(scores=scores.tolist(), rank=rank, hard_choice=rank[0],
                              changed_choice=rank[0] != int(decision["selected_index"]),
                              pair_cost_differences=margins.tolist(),
                              pair_change_from_factual=(margins - factual_margins).tolist(),
                              changed_pair_orders=int((margins.sign() != factual_margins.sign()).sum()))

        records[source] = dict(status="measured", donor_source=donor,
                               identical_preparation_goals=torch.equal(goal, donor_goal),
                               decision_raw=int(decision["raw_start"]), completed_facts=block_index,
                               native_index=int(decision["native_index"]), pairs=list(zip(i.tolist(), j.tolist())),
                               arms=arms, fixed_innovation=_fixed_innovation(model, factual.anchor,
                                                                           factual_pending, mismatched_pending))

    return dict(protocol=dict(
        query="First recorded planning request after at least two complete factual blocks",
        paired_source="Next development source in ascending order, wrapping to the first",
        fixed="Observed prefix, actual packed controls, measured transition goal, query goal and candidate bank",
        scope="Recorded-query score, rank and receipt response only. Alternate activity outcomes and late full-history compute were not tested.",
    ), records=records)
