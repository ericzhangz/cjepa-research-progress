from dataclasses import dataclass

import pytest
import torch
from torch import nn

from general_jepa.train_ant_activity_tree import (
    _decision_record, fixed_menu_regret, gradient_diagnostics, native_planner_cost, objective, validate_row,
)


@dataclass(frozen=True)
class State:
    hidden: torch.Tensor
    anchor: torch.Tensor


@dataclass(frozen=True)
class Pending:
    hidden: torch.Tensor
    prediction: torch.Tensor


class TinyContinuation(nn.Module):
    """Smooth causal example where each receipt changes the next native score."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.31, dtype=torch.float64))
        self.received = []

    def initial(self, observed):
        return State(self.weight.expand(len(observed), 1, 3), observed)

    def prior(self, state, action, goal):
        hidden = torch.tanh(state.hidden + self.weight * action[:, None] + .1 * goal[:, None])
        return Pending(hidden, state.anchor + hidden[:, 0] * action)

    def receive(self, pending, observed):
        updated = State(pending.hidden + .2 * (observed - pending.prediction)[:, None], observed)
        self.received.append(updated)
        return updated

    def rollout(self, state, actions, goal, *, checkpoint_forecast=False):
        batch, candidates, horizon, width = actions.shape
        current = State(state.hidden.repeat_interleave(candidates, 0), state.anchor.repeat_interleave(candidates, 0))
        goal = goal.repeat_interleave(candidates, 0)
        predictions = []
        for action in actions.flatten(0, 1).unbind(1):
            pending = self.prior(current, action, goal)
            current = State(pending.hidden, pending.prediction)
            predictions.append(pending.prediction)
        return torch.stack(predictions, 1).reshape(batch, candidates, horizon, width)


def row_fixture(*, costs=(0., 1., 1., 0.)):
    rng = torch.Generator().manual_seed(90)

    def values(*shape):
        return .2 * torch.randn(*shape, generator=rng, dtype=torch.float64)

    def node(depth, offset=0):
        if depth == 2:
            return dict(terminal_cost=costs[offset])
        actions = values(2, 3, 3)
        actual = values(2, 3, 3)
        children = []
        for index in range(2):
            child = node(depth + 1, offset + index * (2 if depth == 0 else 1))
            child.update(edge_actions=actions[index, :2], edge_observations=actual[index, :2])
            children.append(child)
        return dict(candidate_actions=actions, candidate_actual=actual,
                    candidate_observed=torch.ones(2, 3, dtype=torch.bool), children=children)

    return dict(source=1, split="fit", goal=values(3), history_latents=values(3, 3),
                history_actions=values(2, 3), root=node(0))


def test_native_score_sums_full_goal_and_last_two_without_temporal_minimum():
    predicted = torch.zeros(1, 2, 4, 384, dtype=torch.float64)
    predicted[0, 0, 0, 0] = 1000
    predicted[0, 0, -1, 300] = 3
    predicted[0, 0, -2, 383] = 4
    goal = torch.zeros(1, 384, dtype=torch.float64)
    torch.testing.assert_close(native_planner_cost(predicted, goal), torch.tensor([[25., 0.]], dtype=torch.float64))
    with pytest.raises(ValueError, match="H>=2"):
        native_planner_cost(predicted[:, :, :1], goal)


def test_fixed_menu_regret_keeps_signed_prediction_term_and_nonnegative_scoring_term():
    actual = torch.tensor([0., 1.])
    fortunate_error = fixed_menu_regret(torch.tensor([0., 1.]), torch.tensor([1., 0.]), actual)
    assert fortunate_error["signed_prediction_induced_actual_regret"] == -1.
    assert fortunate_error["nonnegative_scoring_regret"] == 1.
    assert fortunate_error["total_fixed_menu_actual_regret"] == 0.
    harmful_error = fixed_menu_regret(torch.tensor([1., 0.]), torch.tensor([0., 1.]), actual)
    assert harmful_error["signed_prediction_induced_actual_regret"] == 1.
    assert harmful_error["nonnegative_scoring_regret"] == 0.
    assert harmful_error["total_fixed_menu_actual_regret"] == 1.
    assert harmful_error["beyond_menu_global_optimum"] == "unidentifiable"


def test_tree_exact_leaf_expectation_and_credit_cross_both_actual_arrivals():
    model = TinyContinuation()
    row = row_fixture()
    loss, activity, grounding, details = objective(model, row, temperature=.8, grounding_weight=.1)
    decisions = details["decisions"]
    root = decisions["root"]["probability"]
    first = decisions["root/0"]["probability"]
    second = decisions["root/1"]["probability"]
    expected = root[0] * first[1] + root[1] * second[0]
    torch.testing.assert_close(activity, expected)
    torch.testing.assert_close(loss, expected + .1 * grounding)
    assert details["counts"] == dict(prefix_receipts=2, edge_receipts=12, candidate_blocks=18, candidate_targets=18)
    assert details["physical_target_blocks"] == 32
    assert len(model.received) == 14
    diagnostics = gradient_diagnostics(activity, details)
    later = diagnostics["later_decisions_at_first_edge_receipts"]
    assert set(later) == {f"root/{branch}/arrival{block}" for branch in range(2) for block in (1, 2)}
    assert all(item["connected"] and item["l2"] > 0 for item in later.values())
    gradient, = torch.autograd.grad(loss, model.weight)
    assert torch.isfinite(gradient) and abs(gradient) > 0


def test_constant_real_outcomes_are_retained_with_zero_activity_gradient():
    model = TinyContinuation()
    _, activity, _, details = objective(model, row_fixture(costs=(1., 1., 1., 1.)))
    torch.testing.assert_close(activity, torch.tensor(1., dtype=torch.float64))
    gradient, = torch.autograd.grad(activity, model.weight, retain_graph=True)
    assert abs(gradient) < 1e-14
    assert all(item["l2"] < 1e-14 for item in
               gradient_diagnostics(activity, details)["later_decisions_at_first_edge_receipts"].values())


def test_receipt_checkpoint_preserves_the_entire_tree_gradient():
    row = row_fixture()
    model = TinyContinuation()
    direct = objective(model, row)[0]
    direct_gradient, = torch.autograd.grad(direct, model.weight)
    recomputed = objective(model, row, checkpoint_receipts=True)[0]
    recomputed_gradient, = torch.autograd.grad(recomputed, model.weight)
    torch.testing.assert_close(recomputed, direct, rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(recomputed_gradient, direct_gradient, rtol=1e-12, atol=1e-13)


def test_truncated_credit_replays_same_facts_and_cuts_only_earlier_receipt_graph():
    class PredictionRecorder(TinyContinuation):
        def __init__(self):
            super().__init__()
            self.predictions = []

        def prior(self, *args):
            pending = super().prior(*args)
            self.predictions.append(pending.prediction)
            return pending

    row = row_fixture()
    model = PredictionRecorder()
    complete = objective(model, row)
    model.predictions.clear()
    truncated = objective(model, row, credit_prefix_blocks=1)
    for original, cut in zip(complete[:3], truncated[:3], strict=True):
        torch.testing.assert_close(original, cut)
    details = truncated[3]
    assert details["detached_prefix_blocks"] == details["attached_prefix_blocks"] == 1
    assert not details["traces"]["prefix/arrival1"].requires_grad
    assert details["traces"]["prefix/arrival2"].requires_grad
    older_ground, = torch.autograd.grad(truncated[2], model.predictions[0], retain_graph=True)
    assert older_ground.norm() > 0
    older_activity, = torch.autograd.grad(truncated[1], model.predictions[0], retain_graph=True, allow_unused=True)
    assert older_activity is None
    later = gradient_diagnostics(truncated[1], details)["later_decisions_at_first_edge_receipts"]
    assert all(value["connected"] and value["l2"] > 0 for value in later.values())


def test_physical_only_and_conflicting_node_keep_grounding_and_later_credit():
    row = row_fixture()
    row["root"]["oracle_conflict"] = True
    model = TinyContinuation()
    loss, activity, grounding, details = objective(
        model, row, activity_weight=0., activity_gradient_mode="diagnostic_withhold_conflicts")
    torch.testing.assert_close(loss, .1 * grounding)
    assert details["decisions"]["root"]["probability"].requires_grad is False
    assert details["decisions"]["root/0"]["probability"].requires_grad is True
    later = gradient_diagnostics(activity, details)["later_decisions_at_first_edge_receipts"]
    assert all(value["connected"] and value["l2"] > 0 for value in later.values())
    gradient, = torch.autograd.grad(loss, model.weight)
    assert torch.isfinite(gradient) and abs(gradient) > 0


def test_default_full_credit_ignores_oracle_flags_and_preserves_forward_and_main_gradient():
    model = TinyContinuation()
    row = row_fixture()
    reference = objective(model, row)
    reference_gradient, = torch.autograd.grad(reference[0], model.weight)
    row["root"]["oracle_conflict"] = True
    row["root"]["activity_score_gradient"] = False  # Historical metadata cannot filter formal credit.
    full = objective(model, row)
    full_gradient, = torch.autograd.grad(full[0], model.weight)
    torch.testing.assert_close(full_gradient, reference_gradient, rtol=0, atol=0)
    for actual, expected in zip(full[:3], reference[:3], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert full[3]["decisions"]["root"]["probability"].requires_grad
    diagnostic = objective(model, row, activity_gradient_mode="diagnostic_withhold_conflicts")
    for actual, expected in zip(diagnostic[:3], full[:3], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not diagnostic[3]["decisions"]["root"]["probability"].requires_grad


def test_real_terminal_root_keeps_local_grounding_without_inventing_task_choices():
    model, row = TinyContinuation(), row_fixture()
    row["root"] = dict(terminal_cost=1.)
    loss, activity, grounding, details = objective(model, row)
    torch.testing.assert_close(loss, 1. + .1 * grounding)
    assert not activity.requires_grad and not details["decisions"]
    assert _decision_record(details) == dict(nodes={}, hard_policy_actual_cost=1.)
    assert all(not value["connected"] for value in gradient_diagnostics(activity, details)["full_activity"].values())
    gradient, = torch.autograd.grad(loss, model.weight)
    assert torch.isfinite(gradient) and gradient.norm() > 0


def test_late_training_uses_same_anchor_neutral_preparation_and_true_goal_forecasts():
    class GoalRecorder(TinyContinuation):
        def __init__(self):
            super().__init__()
            self.receipt_goals, self.forecast_goals = [], []

        def prior(self, state, action, goal):
            self.last_goal = goal
            return super().prior(state, action, goal)

        def receive(self, pending, observed):
            self.receipt_goals.append(self.last_goal)
            return super().receive(pending, observed)

        def rollout(self, state, actions, goal, **kwargs):
            self.forecast_goals.append(goal)
            return super().rollout(state, actions, goal, **kwargs)

    row, model = row_fixture(), GoalRecorder()
    objective(model, row, goal_timing="late")
    torch.testing.assert_close(model.receipt_goals[0], row["history_latents"][:1])
    torch.testing.assert_close(model.receipt_goals[1], row["history_latents"][1:2])
    assert len(model.receipt_goals) == 14 and len(model.forecast_goals) == 3
    for goal in model.forecast_goals:
        torch.testing.assert_close(goal, row["goal"][None])


def native_row_fixture():
    def node(depth):
        if depth == 2:
            return dict(terminal_cost=1.)
        horizon = 18 if depth == 0 else 17
        actions = torch.zeros(2, horizon, 40)
        actual = torch.zeros(2, horizon, 384)
        children = []
        for index in range(2):
            child = node(depth + 1)
            child.update(edge_actions=actions[index, :2], edge_observations=actual[index, :2])
            children.append(child)
        return dict(candidate_actions=actions, candidate_actual=actual,
                    candidate_observed=torch.ones(2, horizon, dtype=torch.bool), children=children)

    return dict(source=1, split="fit", goal=torch.zeros(384), history_latents=torch.zeros(11, 384),
                history_actions=torch.zeros(10, 40), root=node(0))


def test_validation_rejects_unobserved_menu_branch_and_changed_committed_action(monkeypatch):
    from general_jepa import ant_activity_tree_data

    monkeypatch.setattr(ant_activity_tree_data, "planning_horizon", lambda raw: 18 if raw == 50 else 17)
    row = native_row_fixture()
    counts = validate_row(row)
    assert counts["leaves"] == 4 and counts["real_edges"] == 6 and counts["candidate_blocks"] == 104
    row["root"]["children"].pop()
    with pytest.raises(ValueError, match="real child"):
        validate_row(row)
    row = native_row_fixture()
    row["root"]["children"][0]["edge_actions"] = torch.ones(2, 40)
    with pytest.raises(AssertionError):
        validate_row(row)
