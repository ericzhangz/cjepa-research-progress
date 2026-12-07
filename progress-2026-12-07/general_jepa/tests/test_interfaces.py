"""Boundary tests only: no model training, trajectories or environment runs."""
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from general_jepa import (CEMInitialization, CheckedPotential, InternalState, InternalStepContext,
                          LowRankPotential, ObservationReceipt, commit_observation, prepare_cem)


def recurrent_field():
    path = (Path(__file__).resolve().parents[2] / "runs" / "prbd_lewm_tension_20261130"
            / "activity_jepa_anchored_geometry_20261206" / "recurrent_geometry.py")
    spec = importlib.util.spec_from_file_location("existing_recurrent_field_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RecurrentGeometry(dim=12, rank=3).double()


def inputs():
    generator = torch.Generator().manual_seed(42)
    return tuple(torch.randn(2, 12, generator=generator, dtype=torch.float64) for _ in range(4))


def test_objective_receipt_preserves_real_encoding_and_signed_prediction_error():
    prior, observed, _, _ = inputs()
    prior.requires_grad_()
    observed.requires_grad_()
    receipt = commit_observation(prior, observed)
    assert torch.equal(receipt.observed, observed)
    assert receipt.observed.data_ptr() != observed.data_ptr()
    torch.testing.assert_close(receipt.residual, observed - prior)
    receipt.residual.sum().backward()
    assert torch.equal(observed.grad, torch.ones_like(observed))
    assert torch.equal(prior.grad, -torch.ones_like(prior))
    assert torch.equal(commit_observation(observed, observed).residual, torch.zeros_like(observed))


def test_receipt_public_reads_and_constructor_inputs_do_not_alias_stored_facts():
    prior, observed, _, _ = inputs()
    original_observed = observed.clone()
    residual = observed - prior
    original_residual = residual.clone()
    receipt = ObservationReceipt(observed, residual)
    observed.zero_()
    residual.fill_(123)
    public_observation, public_residual = receipt.observed, receipt.residual
    assert torch.equal(public_observation, original_observed)
    assert torch.equal(public_residual, original_residual)
    public_observation.fill_(-456)
    public_residual.zero_()
    assert torch.equal(receipt.observed, original_observed)
    assert torch.equal(receipt.residual, original_residual)
    assert torch.equal(observed, torch.zeros_like(observed))
    assert torch.equal(residual, torch.full_like(residual, 123))


def test_receipt_rejects_silent_broadcasting_and_nonfinite_facts():
    prior, observed, _, _ = inputs()
    with pytest.raises(ValueError, match="matching"):
        commit_observation(prior[:1], observed)
    observed[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        commit_observation(prior, observed)


def test_real_arrivals_update_only_u_and_preserve_cross_arrival_gradient():
    prior, first, second, goal = inputs()
    state = InternalState()
    initial = torch.zeros_like(prior, requires_grad=True)
    receipt1 = commit_observation(prior, first)
    work1 = state.receive(receipt1, goal, initial)
    receipt2 = commit_observation(first, second)
    work2 = state.receive(receipt2, goal, work1)
    torch.testing.assert_close(work2, 0.8 * work1 + 0.2 * (second - first))
    assert torch.equal(receipt1.observed, first) and torch.equal(receipt2.observed, second)
    assert torch.equal(initial, torch.zeros_like(initial))
    work2.sum().backward()
    torch.testing.assert_close(initial.grad, torch.full_like(initial, 0.64))


def test_between_observation_operation_must_be_supplied_and_cannot_overwrite_facts():
    predicted, goal, work, _ = inputs()
    action = torch.ones(2, 1, dtype=work.dtype)
    context = InternalStepContext(predicted, action)
    with pytest.raises(NotImplementedError, match="Supply transition"):
        InternalState().step_internal_state(work, context, goal, False)
    saved = [value.clone() for value in (predicted, goal, work, action)]

    # A deliberately mutating extension tests isolation, not a proposed mechanism.
    def supplied_update(private_work, private_context, private_goal, obs_available):
        assert not obs_available and private_context.receipt is None
        private_context.predicted.zero_()
        private_goal.zero_()
        private_context.executed_action.fill_(2)
        return private_work.add_(private_context.executed_action)

    result = InternalState(transition=supplied_update).step_internal_state(work, context, goal, False)
    torch.testing.assert_close(result, work + 2)
    for actual, original in zip((predicted, goal, work, action), saved):
        assert torch.equal(actual, original)


def test_unified_step_exposes_predictions_without_facts_and_real_residuals_on_arrival():
    predicted, observed, goal, work = inputs()
    predicted.requires_grad_()
    action = torch.ones(2, 1, dtype=work.dtype)
    receipt = commit_observation(predicted, observed)
    calls = []

    # This fixture merely routes available tensors; it specifies no evolution law.
    def supplied_transition(private_work, context, private_goal, obs_available):
        calls.append(obs_available)
        return context.receipt.residual if obs_available else context.predicted

    state = InternalState(transition=supplied_transition)
    no_observation = state.step_internal_state(work, InternalStepContext(predicted, action), goal, False)
    real_arrival = state.step_internal_state(work, InternalStepContext(predicted, action, receipt), goal, True)
    torch.testing.assert_close(no_observation, predicted)
    torch.testing.assert_close(real_arrival, observed - predicted)
    no_observation.sum().backward()
    assert torch.equal(predicted.grad, torch.ones_like(predicted))
    assert calls == [False, True]
    assert torch.equal(receipt.observed, observed)


def test_unified_step_rejects_inconsistent_facts_and_never_substitutes_ema():
    predicted, observed, goal, work = inputs()
    action = torch.ones(2, 1, dtype=work.dtype)
    receipt = commit_observation(predicted, observed)
    state = InternalState()
    context = InternalStepContext(predicted, action, receipt)
    with pytest.raises(NotImplementedError, match="Supply transition"):
        state.step_internal_state(work, context, goal, True)
    with pytest.raises(ValueError, match="obs_available"):
        state.step_internal_state(work, context, goal, False)
    with pytest.raises(ValueError, match="obs_available"):
        state.step_internal_state(work, InternalStepContext(predicted, action), goal, True)
    with pytest.raises(ValueError, match="residual"):
        state.step_internal_state(work, InternalStepContext(predicted + 1, action, receipt), goal, True)


def test_unified_arrival_transition_cannot_mutate_a_real_receipt():
    predicted, observed, goal, work = inputs()
    receipt = commit_observation(predicted, observed)
    original_observed, original_residual = observed.clone(), receipt.residual.clone()
    context = InternalStepContext(predicted, torch.ones(2, 1, dtype=work.dtype), receipt)

    def mutating_transition(private_work, private_context, private_goal, obs_available):
        private_context.receipt.observed.zero_()
        return private_context.receipt.residual.zero_()

    result = InternalState(transition=mutating_transition).step_internal_state(work, context, goal, True)
    assert torch.equal(result, torch.zeros_like(work))
    assert torch.equal(observed, original_observed)
    assert torch.equal(receipt.residual, original_residual)


def test_modular_potential_and_path_scores_match_existing_recurrent_field():
    torch.manual_seed(9)
    field = recurrent_field()
    scoring = LowRankPotential(field)
    predicted, goal, work, _ = inputs()
    torch.testing.assert_close(scoring(predicted, goal, work), field.potential(predicted, goal, work))
    path = torch.stack((predicted, predicted + 1, predicted - 1), dim=1)
    torch.testing.assert_close(scoring.cost(path, goal, work), field.cost(path, goal, work))
    for state in (work, work * 1000, torch.zeros_like(work)):
        assert torch.equal(scoring(goal, goal, state), torch.zeros(2, dtype=goal.dtype))


def test_same_weight_scoring_reads_u_preserves_it_and_remains_differentiable():
    torch.manual_seed(10)
    scoring = LowRankPotential(recurrent_field())
    predicted, goal, work, _ = inputs()
    work.requires_grad_()
    original = work.detach().clone()
    full = scoring(predicted, goal, work)
    empty = scoring(predicted, goal, torch.zeros_like(work))
    assert not torch.allclose(full, empty)
    full.sum().backward()
    assert torch.equal(work, original)
    assert torch.isfinite(work.grad).all() and work.grad.abs().sum() > 0


class ZeroField(nn.Module):
    def basis(self, predicted, goal, work):
        return predicted.new_zeros((*predicted.shape, 1))


class SuppliedPotential(nn.Module):
    def forward(self, predicted, goal, work):
        # An intentionally elementary asymmetric contract fixture, not a method.
        difference = predicted - goal
        scale = torch.where((difference * work).sum(-1) >= 0, 1., 2.)
        return difference.square().sum(-1) * scale


def test_supplied_asymmetric_potential_is_consumed_without_a_transform():
    predicted, goal, work, _ = inputs()
    implementation = SuppliedPotential()
    scoring = CheckedPotential(implementation)
    assert torch.equal(scoring(goal, goal, work), torch.zeros(2, dtype=goal.dtype))
    forward = scoring(predicted, goal, work)
    reflected = scoring(2 * goal - predicted, goal, work)
    assert not torch.allclose(forward, reflected)
    assert torch.equal(forward, implementation(predicted, goal, work))


def test_external_potential_fails_fast_instead_of_repairing_its_values():
    predicted, goal, work, _ = inputs()

    class Invalid(nn.Module):
        def __init__(self, offset):
            super().__init__()
            self.offset = offset

        def forward(self, state, target, private_work):
            return (state - target).square().sum(-1) + self.offset

    with pytest.raises(ValueError, match="V\\(g, g, u\\)"):
        CheckedPotential(Invalid(1))(predicted, goal, work)
    with pytest.raises(ValueError, match="nonnegative"):
        CheckedPotential(Invalid(-1000))(predicted, goal, work)


def test_extensions_cannot_mutate_the_candidate_root():
    predicted, goal, work, _ = inputs()
    original = tuple(value.clone() for value in (predicted, goal, work))

    class MutatingField(ZeroField):
        def basis(self, state, target, private_work):
            state.zero_()
            target.zero_()
            private_work.zero_()
            return super().basis(state, target, private_work)

    LowRankPotential(MutatingField())(predicted, goal, work)
    for actual, saved in zip((predicted, goal, work), original):
        assert torch.equal(actual, saved)


def test_cem_initialization_preserves_existing_warm_plan_without_a_hook():
    mean = torch.arange(10, dtype=torch.float64).reshape(5, 2)
    scale = torch.ones_like(mean)
    work = torch.ones(1, 12, dtype=mean.dtype)
    initial = prepare_cem(mean, scale, work)
    assert torch.equal(initial.mean, mean) and torch.equal(initial.scale, scale)
    initial.mean.zero_()
    assert not torch.equal(initial.mean, mean)


def test_cem_supplied_initializer_reads_private_u_and_controls_solver_inputs():
    mean = torch.zeros(5, 2, dtype=torch.float64)
    scale = torch.ones_like(mean)
    work = torch.ones(1, 12, dtype=mean.dtype)

    def supplied_initializer(private_mean, private_scale, private_work):
        private_mean.add_(private_work.mean())
        private_work.zero_()
        return CEMInitialization(private_mean, private_scale * 0.5)

    initial = prepare_cem(mean, scale, work, supplied_initializer)
    assert torch.equal(initial.mean, torch.ones_like(mean))
    assert torch.equal(initial.scale, scale * 0.5)
    assert torch.equal(mean, torch.zeros_like(mean))
    assert torch.equal(work, torch.ones_like(work))
    with pytest.raises(ValueError, match="negative"):
        prepare_cem(mean, scale, work, lambda m, s, u: CEMInitialization(m, -s))
