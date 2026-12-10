import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.ant_hidden_policy import preparation_goal
from general_jepa.fourroom_full_activity import candidate_scores, mixed_probabilities
from general_jepa.full_activity_adjoint import (
    activity_batch_gradients, activity_component_gradients, check_adjoint_consistency, leave_one_out,
)
from general_jepa.stateful_jepa import HiddenContinuationJEPA, LoRALinear
from general_jepa.tests.test_stateful_jepa import Host


def _model():
    torch.manual_seed(132)
    model = HiddenContinuationJEPA(Host(), visual_dim=4, mechanism="incremental").double().eval()
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, LoRALinear):
                layer.up.normal_(std=0.03)
    return model


@torch.no_grad()
def _episode(model, index=0, *, success=True, timing="early"):
    generator = torch.Generator().manual_seed(92 + index)
    setup = torch.Generator().manual_seed(91)

    def random(*dims):
        return torch.randn(*dims, generator=generator, dtype=torch.double)

    anchor, goal = torch.randn(2, 1, 6, generator=setup, dtype=torch.double)
    state = model.initial(anchor)
    decisions, blocks = [], []
    for count in (2, 1):
        plans = random(3, count, 2)
        scores = candidate_scores(model, state, plans, goal)
        probabilities = mixed_probabilities(scores, 0, count * 6)
        decisions.append(dict(block_index=len(blocks), candidates=plans, scores=scores, probabilities=probabilities,
                              native_index=0, selected_index=2, probe_indices=torch.tensor([0, 2]),
                              probe_observations=random(2, count, 6)))
        for action in plans[2]:
            observed = random(1, 6)
            state = model.receive(model.prior(state, action[None], preparation_goal(state, goal, timing)), observed)
            blocks.append(dict(action=action, observed=observed[0]))
    return dict(initial_anchor=anchor[0], goal=goal[0], source=17, repeat=index, success=success,
                cost=float(not success), decisions=decisions, blocks=blocks, sampling_seed=92 + index,
                timing=timing, selection="sample")


def _reference_loss(model, episodes, advantages):
    # Ordinary full graph with independently composed mixture and both losses.
    activity_terms, grounding_blocks = [], []
    for episode, advantage in zip(episodes, advantages, strict=True):
        goal = episode["goal"][None]
        state = model.initial(episode["initial_anchor"][None])
        decisions = {d["block_index"]: d for d in episode["decisions"]}
        for index, block in enumerate(episode["blocks"]):
            if index in decisions:
                d = decisions[index]
                forecast = model.rollout(state, d["candidates"][None], goal)[0]
                window = forecast[:, -2:]
                score = (window - goal).square().sum((-1, -2))
                q = (-score / (window.shape[1] * window.shape[2])).softmax(dim=0)
                mixture = 0.7 * q + 0.1 / len(q)
                native = torch.zeros_like(q)
                native[d["native_index"]] = 0.2
                activity_terms.append(advantage * (mixture + native)[d["selected_index"]].log())
                predicted = forecast.index_select(0, d["probe_indices"])
                grounding_blocks.extend((predicted - d["probe_observations"]).square().mean(-1).flatten().unbind())
            pending = model.prior(state, block["action"][None], goal)
            observed = block["observed"][None]
            grounding_blocks.append((pending.prediction - observed).square().mean())
            state = model.receive(pending, observed)
    return torch.stack(activity_terms).sum() / len(episodes), torch.stack(grounding_blocks).mean()


def test_exact_recomputed_adjoint_matches_full_graph_with_two_decisions():
    model = _model()
    with sdpa_kernel(SDPBackend.MATH):
        episode = _episode(model)
        result = check_adjoint_consistency(model, episode, max_blocks=3)
        assert result["passed"] and result["blocks"] == 3 and result["decisions"] == 2
        assert result["max_abs_parameter_error"] < 1e-10
        assert result["activity_grad_norm"] > 0
        assert all(parameter.grad is None for parameter in model.parameters())


def test_full_activity_batch_uses_signed_mixture_credit_and_exact_grounding():
    model = _model()
    with sdpa_kernel(SDPBackend.MATH):
        episodes = [_episode(model, i, success=i == 1) for i in range(4)]
        advantages = leave_one_out(episodes)
        assert advantages == pytest.approx([1 / 3, -1., 1 / 3, 1 / 3])
        activity, grounding = _reference_loss(model, episodes, advantages)
        parameters = [p for p in model.parameters() if p.requires_grad]
        expected = torch.autograd.grad(activity + 0.1 * grounding, parameters)
        metrics = activity_batch_gradients(model, episodes)
        assert metrics["activity_loss"] == pytest.approx(float(activity.detach()))
        assert metrics["grounding_loss"] == pytest.approx(float(grounding.detach()))
        assert metrics["activity_credit_nonzero"] and metrics["activity_grad_norm"] > 0
        assert metrics["parameter_activity_grad_norm"]["roles"] > 0
        assert metrics["factual_receipts"] == 12 and metrics["candidate_target_blocks"] == 24
        for parameter, gradient in zip(parameters, expected, strict=True):
            torch.testing.assert_close(parameter.grad, gradient, rtol=1e-7, atol=1e-10)


def test_flat_outcomes_have_zero_activity_credit_and_grounding_can_be_off_policy():
    model = _model()
    with sdpa_kernel(SDPBackend.MATH):
        episodes = [_episode(model, i) for i in range(4)]
        metrics = activity_batch_gradients(model, episodes)
        assert not metrics["activity_credit_nonzero"] and metrics["activity_grad_norm"] == 0
        assert metrics["grounding_grad_norm"] > 0

        episodes[0]["decisions"][0]["probabilities"] = torch.tensor([0.05, 0.05, 0.90], dtype=torch.double)
        with pytest.raises(AssertionError, match="Recorded mixture does not match replay"):
            activity_batch_gradients(model, episodes)
        paired_physical = activity_batch_gradients(model, episodes, activity_weight=0.0)
        assert paired_physical["activity_grad_norm"] == 0
        assert paired_physical["grounding_grad_norm"] == pytest.approx(metrics["grounding_grad_norm"])


def test_activity_component_keeps_original_batch_denominator_and_exact_gradient():
    model = _model()
    with sdpa_kernel(SDPBackend.MATH):
        active = [_episode(model, i, success=i == 1) for i in range(4)]
        inactive = [dict(_episode(model, i), source=18) for i in range(4)]
        episodes = active + inactive
        advantages = leave_one_out(episodes)
        activity, _ = _reference_loss(model, episodes, advantages)
        parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
        expected = torch.autograd.grad(activity, tuple(parameters.values()))
        actual = activity_component_gradients(model, episodes)
        assert actual["active_episodes"] == 4
        assert actual["signed_advantages"] == advantages
        assert actual["activity_loss"] == pytest.approx(float(activity.detach()))
        assert set(actual["source_gradients"]) == {17}
        for (name, _), gradient in zip(parameters.items(), expected, strict=True):
            torch.testing.assert_close(actual["gradients"][name], gradient, rtol=1e-7, atol=1e-10)
            torch.testing.assert_close(actual["source_gradients"][17][name], gradient, rtol=1e-7, atol=1e-10)
