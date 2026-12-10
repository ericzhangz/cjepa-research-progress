import math

import pytest
import torch

from general_jepa.activity_completion import expected_activity_cost, visual_grounding_loss


def test_expected_cost_and_signed_gradient_with_unknown_branches():
    temperature = .7
    scores = torch.tensor([[0., temperature * math.log(2), float("nan"), temperature * math.log(4)],
                           [float("inf"), 2., 2., -float("inf")]], dtype=torch.float64, requires_grad=True)
    costs = torch.tensor([[0., 1., float("nan"), 2.],
                          [float("inf"), 2., 4., float("nan")]], dtype=torch.float64, requires_grad=True)
    valid = torch.tensor([[True, True, False, True], [False, True, True, False]])
    probability = torch.tensor([[4 / 7, 2 / 7, 0., 1 / 7], [0., .5, .5, 0.]], dtype=torch.float64)
    expected = torch.tensor([4 / 7, 3.], dtype=torch.float64)

    risk = expected_activity_cost(scores, costs, valid, temperature=temperature)
    torch.testing.assert_close(risk, expected)
    gradient, target_gradient = torch.autograd.grad(risk.sum(), (scores, costs), allow_unused=True)
    truth = costs.detach().masked_fill(~valid, 0)
    analytic = probability * (expected[:, None] - truth) / temperature
    torch.testing.assert_close(gradient, analytic)
    torch.testing.assert_close(gradient.sum(-1), torch.zeros_like(expected))
    assert gradient[0, 0] > 0 and gradient[0, 3] < 0
    assert torch.equal(gradient[~valid], torch.zeros_like(gradient[~valid]))
    assert target_gradient is None


def test_expected_cost_is_invariant_to_common_per_root_planner_offset():
    scores = torch.tensor([[1., 4., 3.], [0., 2., 4.]], dtype=torch.float64)
    truth = torch.tensor([[False, True, False], [True, False, False]])
    valid = torch.ones_like(truth)
    original = expected_activity_cost(scores, truth, valid, temperature=.2)
    translated = expected_activity_cost(scores + torch.tensor([1000., -23.])[:, None], truth, valid, temperature=.2)
    torch.testing.assert_close(translated, original)


def test_expected_cost_rejects_insufficient_support_and_unavailable_temperature():
    values = torch.tensor([[0., 1.], [2., 3.]])
    valid = torch.tensor([[True, True], [True, False]])
    with pytest.raises(ValueError, match="at least two"):
        expected_activity_cost(values, values, valid, temperature=.5)
    with pytest.raises(ValueError, match="Temperature"):
        expected_activity_cost(values, values, torch.ones_like(valid), temperature=0.)
    incomplete = values.clone()
    incomplete[0, 0] = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        expected_activity_cost(values, incomplete, torch.ones_like(valid), temperature=.5)


def test_visual_grounding_masks_missing_tail_vectors_and_detaches_targets():
    valid = torch.tensor([[[True, False], [False, True]], [[False, False], [True, False]]])
    predictions = torch.full((*valid.shape, 2), float("nan"), dtype=torch.float64)
    targets = torch.full_like(predictions, float("inf"))
    predictions[valid] = torch.tensor([[1., 3.], [0., 2.], [-1., 2.]], dtype=predictions.dtype)
    targets[valid] = torch.tensor([[0., 1.], [0., 0.], [-2., 2.]], dtype=targets.dtype)
    predictions.requires_grad_()
    targets.requires_grad_()

    loss = visual_grounding_loss(predictions, targets, valid)
    torch.testing.assert_close(loss, torch.tensor([2.25, .5], dtype=loss.dtype))
    gradient, target_gradient = torch.autograd.grad(loss.sum(), (predictions, targets), allow_unused=True)
    torch.testing.assert_close(gradient[valid], torch.tensor([[.5, 1.], [0., 1.], [1., 0.]], dtype=loss.dtype))
    assert torch.equal(gradient[~valid], torch.zeros_like(gradient[~valid]))
    assert target_gradient is None


def test_visual_grounding_accepts_single_step_and_requires_real_vectors():
    predictions = torch.tensor([[[0., 1.], [2., 3.]]])
    targets = torch.zeros_like(predictions)
    valid = torch.tensor([[True, False]])
    torch.testing.assert_close(visual_grounding_loss(predictions, targets, valid), torch.tensor([.5]))
    with pytest.raises(ValueError, match="at least one"):
        visual_grounding_loss(predictions, targets, torch.zeros_like(valid))
