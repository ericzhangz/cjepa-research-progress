"""Stage 1 causal and numerical contracts with the existing LeWM context."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from general_jepa.lewm_rollout import _native_module
from general_jepa.tension_flow import TensionJEPA


class AlignedPredictor(nn.Module):
    latent_dim = 12
    action_dim = 5
    history_length = 3

    def __init__(self):
        super().__init__()
        self.control = nn.Linear(self.action_dim, self.latent_dim)

    def predict(self, states, actions):
        return 0.65 * states[:, -1] + 0.2 * states.mean(1) + self.control(actions[:, -1])


@pytest.fixture
def scenario():
    torch.manual_seed(415)
    host = AlignedPredictor().double()
    scale = torch.linspace(0.7, 1.5, host.latent_dim, dtype=torch.double)
    model = TensionJEPA(host, scale, work_dim=7, rank=4, hidden_dim=8)
    latent_context = _native_module("lewm_context").LatentContext
    source = torch.randn(2, 6, host.latent_dim, dtype=torch.double)
    commands = torch.randn(2, 4, host.action_dim, dtype=torch.double)
    candidates = torch.randn(2, 3, 4, host.action_dim, dtype=torch.double)
    root = latent_context.start(source[:, 0], host.history_length)
    root = root.commit(commands[:, 0], source[:, 1]).commit(commands[:, 1], source[:, 2])
    return model, root, commands[:, 2:], source[:, 3:5], source[:, -1], candidates


def test_physical_prior_and_context_are_exact_under_goal_and_work_permutation(scenario):
    model, root, commands, observations, goal, candidates = scenario
    work = torch.randn_like(model.initial_work(goal))
    alternatives = ((work, goal), (work.flip(0), goal), (work, goal.flip(0)))
    trajectories = []
    for state, objective in alternatives:
        context = root
        facts = []
        for action, observed in zip(commands.unbind(1), observations.unbind(1)):
            preparation = model.prepare(context, state, action, objective)
            update = model.receive(preparation, observed)
            state, context = update.work, update.context
            facts.extend((preparation.prior, context.states, context.actions))
            assert torch.equal(context.current, observed)
        facts.append(model.forecast(context, state, candidates, objective).physical)
        trajectories.append(facts)
    for other in trajectories[1:]:
        for expected, actual in zip(trajectories[0], other):
            assert torch.equal(expected, actual)


def test_order_does_not_mutate_the_public_state_and_both_arms_remain_read_only(scenario):
    model, root, commands, observations, goal, candidates = scenario
    preparation = model.prepare(root, model.initial_work(goal), commands[:, 0], goal)
    public = model.receive(preparation, observations[:, 0])
    state_before = public.context.states.clone()
    actions_before = public.context.actions.clone()
    work_before = public.work.clone()
    first = model.forecast(public.context, public.work, candidates, goal)
    second = model.forecast(public.context, public.work, candidates.flip(1), goal)
    third = model.forecast(public.context, public.work, candidates, goal)
    for name in ("physical", "modulated", "native_cost", "modulated_cost", "star_cost"):
        actual = getattr(first, name)
        reordered = getattr(second, name).flip(1)
        repeated = getattr(third, name)
        torch.testing.assert_close(actual, reordered, rtol=0, atol=0)
        assert torch.equal(actual, repeated)
    assert torch.equal(public.context.states, state_before)
    assert torch.equal(public.context.actions, actions_before)
    assert torch.equal(public.work, work_before)


def test_zero_state_has_exact_native_predictions_and_costs(scenario):
    model, root, _, _, goal, candidates = scenario
    empty = model.initial_work(goal)
    output = model.forecast(root, empty, candidates, goal)
    native = root.repeat_interleave(candidates.shape[1]).rollout(
        candidates.flatten(0, 1), model.host.predict).reshape_as(output.physical)
    assert torch.equal(output.physical, native)
    assert torch.equal(output.modulated, native)
    assert torch.equal(output.native_cost, output.modulated_cost)
    assert torch.equal(output.native_cost, output.star_cost)


def test_second_prepared_basis_uses_first_feedback_and_keeps_the_gradient(scenario):
    model, root, commands, observations, goal, candidates = scenario
    initial = model.initial_work(goal)
    event1 = model.prepare(root, initial, commands[:, 0], goal)
    first = model.receive(event1, observations[:, 0])
    event2 = model.prepare(first.context, first.work, commands[:, 1], goal)
    reset = model.prepare(first.context, initial, commands[:, 1], goal)
    assert torch.equal(event2.prior, reset.prior)
    assert not torch.equal(event2.basis, reset.basis)
    torch.testing.assert_close(event2.basis.mT @ event2.basis,
                               torch.eye(model.rank, dtype=goal.dtype).expand(2, -1, -1))
    full = model.receive(event2, observations[:, 1])
    replacement = model.receive(event2, observations[:, 1], basis=reset.basis)
    assert torch.equal(full.context.states, replacement.context.states)
    assert not torch.equal(full.work, replacement.work)

    # Detach the other u1 -> u2 route to prove this gradient goes through P2.
    basis_only = model.receive(replace(event2, work_prior=event2.work_prior.detach()), observations[:, 1])
    output = model.forecast(basis_only.context, basis_only.work, candidates, goal)
    for objective in (output.modulated_cost.sum(), output.star_cost.sum()):
        grad_basis, grad_history = torch.autograd.grad(objective, (event2.basis, first.work),
                                                       retain_graph=True)
        for gradient in (grad_basis, grad_history):
            assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert all(not parameter.requires_grad for parameter in model.host.parameters())


def test_receipt_projects_only_prepared_directions_and_marks_missing_frames(scenario):
    model, root, commands, _, goal, _ = scenario
    prepared = model.prepare(root, model.initial_work(goal), commands[:, 0], goal)
    standard = torch.randn_like(prepared.prior)
    projector = prepared.basis @ prepared.basis.mT
    residual = standard - (projector @ standard.unsqueeze(-1)).squeeze(-1)
    observed = prepared.prior + model.scale * residual
    orthogonal = model.receive(prepared, observed)
    expected_zero = torch.zeros_like(orthogonal.projected_innovation)
    torch.testing.assert_close(orthogonal.projected_innovation, expected_zero, atol=3e-15, rtol=0)
    missing = model.receive(prepared, None)
    confirmed = model.receive(prepared, prepared.prior)
    assert missing.observed is False and missing.projected_innovation is None
    assert confirmed.observed is True and torch.equal(confirmed.projected_innovation, expected_zero)
    assert torch.equal(missing.context.current, confirmed.context.current)
    assert not torch.equal(confirmed.work, missing.work)


def test_modulated_offset_is_bounded_and_star_has_its_unique_goal_zero(scenario):
    model, root, _, _, goal, candidates = scenario
    work = torch.randn_like(model.initial_work(goal)) * 75
    forecast = model.forecast(root, work, candidates, goal)
    assert (torch.linalg.vector_norm(forecast.offset, dim=-1) <= model.correction_limit).all()
    assert not torch.equal(forecast.modulated, forecast.physical)
    assert not torch.equal(forecast.star_cost, forecast.native_cost)
    target = goal[:, None, None].expand_as(forecast.physical)
    zeros = model.star_potential(target, goal, work)
    assert torch.equal(zeros, torch.zeros_like(zeros))
    expected_bound = 0.5 * (1 - model.kappa)**2 * (
        (forecast.physical - target) / model.scale).square().sum(-1)
    assert (model.star_potential(forecast.physical, goal, work) >= expected_bound).all()
    model.train()
    assert model.training and not model.host.training
