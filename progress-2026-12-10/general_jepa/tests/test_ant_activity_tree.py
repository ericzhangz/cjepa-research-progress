from dataclasses import dataclass

import pytest
import torch
from torch import nn

from general_jepa.train_ant_activity_tree import gradient_diagnostics, native_planner_cost, objective, validate_row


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
