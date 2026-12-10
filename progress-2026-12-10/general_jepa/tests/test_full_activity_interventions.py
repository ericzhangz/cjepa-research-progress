from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.ant_hidden_policy import AntHiddenPolicy
from general_jepa.fourroom_full_activity import candidate_scores
from general_jepa.full_activity_interventions import preparation_interventions
from general_jepa.stateful_jepa import HiddenContinuationJEPA
from general_jepa.tests.test_stateful_jepa import Host


def test_preparation_interventions_use_identical_facts_and_same_query():
    generator = torch.Generator().manual_seed(129)
    model = HiddenContinuationJEPA(Host(), visual_dim=4).eval()
    model.host.model.level = 0
    episodes = {}
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        for source in (29, 25):
            anchor, goal, first, final = torch.randn(4, 6, generator=generator)
            actions = torch.randn(2, 2, generator=generator)
            candidates = torch.randn(3, 2, 2, generator=generator)
            policy = AntHiddenPolicy(model)
            policy.reset(anchor[None], goal[None])
            blocks = []
            for action, fact in zip(actions, (first, final), strict=True):
                policy.issue(action[None])
                policy.submit(fact[None])
                blocks.append(dict(action=action, observed=fact))
            scores = candidate_scores(model, policy.public, candidates, goal[None])
            # A partial terminal block lies strictly after the recorded query.
            episodes[source] = dict(timing="early", selection="hard", initial_anchor=anchor, goal=goal,
                                    blocks=[*blocks, dict(observed=None)], decisions=[dict(block_index=0),
                                        dict(block_index=2, raw_start=10, candidates=candidates,
                                             scores=scores, native_index=0, selected_index=int(scores.argmin()))])

        with (patch.object(model, "prior", wraps=model.prior) as prior,
              patch.object(model, "receive", wraps=model.receive) as receive,
              patch.object(model, "rollout", wraps=model.rollout) as rollout):
            report = preparation_interventions(model, episodes)

    for source, donor in ((25, 29), (29, 25)):
        offset = 0 if source == 25 else 1
        episode, record = episodes[source], report["records"][source]
        goal = episode["goal"][None]
        assert record["status"] == "measured" and record["donor_source"] == donor
        assert record["decision_raw"] == 10
        arm_goals = [goal, goal, episodes[donor]["goal"][None], goal]
        for step, preparation_goal in enumerate(arm_goals):
            actual = episode["blocks"][step % 2]
            k = 4 * offset + step
            torch.testing.assert_close(prior.call_args_list[k].args[1], actual["action"][None])
            torch.testing.assert_close(prior.call_args_list[k].args[2], preparation_goal)
            torch.testing.assert_close(receive.call_args_list[k].args[1], actual["observed"][None])
        assert prior.call_count == receive.call_count == 8

        for call in rollout.call_args_list[3 * offset:3 * (offset + 1)]:
            state, candidates, query_goal = call.args
            torch.testing.assert_close(state.anchor, episode["blocks"][1]["observed"][None])
            torch.testing.assert_close(candidates, episode["decisions"][1]["candidates"][None])
            torch.testing.assert_close(query_goal, goal)
        scores = episode["decisions"][1]["scores"]
        assert record["arms"]["factual"]["hard_choice"] == int(scores.argmin())
        assert record["arms"]["factual"]["changed_pair_orders"] == 0
        assert record["fixed_innovation"]["innovation_l2"] > 0
