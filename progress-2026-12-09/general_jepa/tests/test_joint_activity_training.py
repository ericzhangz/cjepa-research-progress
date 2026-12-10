import pytest
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.activity_completion import visual_grounding_loss
from general_jepa.stateful_jepa import JointPredictiveDynamics
from general_jepa.tests.test_joint_predictive import ScalarDynamics
from general_jepa.tests.test_stateful_jepa import Host
from general_jepa.train_stateful_jepa import _clip_gradients, objective


def row_fixture():
    generator = torch.Generator().manual_seed(17)

    def values(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    observed = torch.tensor([[True, False, True], [False, True, False]])
    return dict(history_latents=values(3, 6), history_actions=values(2, 2),
                candidate_actions=values(2, 3, 2), goal=values(4),
                cost=torch.tensor([0., 1.], dtype=torch.float64),
                actual=values(2, 3, 6).masked_fill(~observed[..., None], torch.nan), observed=observed)


class GroundedScalar(ScalarDynamics):
    def __init__(self):
        super().__init__(curvature=.6)
        self.sensor_offset = nn.Parameter(torch.tensor(.15, dtype=torch.float64))

    def physical(self, u, anchor, action):
        return super().physical(u, anchor, action) + self.sensor_offset


def test_grounding_uses_precommit_predictions_and_pools_observed_blocks():
    model = GroundedScalar().double().train()
    row = row_fixture()
    history, goal = row["history_latents"], row["goal"][None]
    state = model.initial(history[:1])
    prior_sensors, expected_gaps = [], []
    for action, observed in zip(row["history_actions"], history[1:], strict=True):
        action, observed = action[None], observed[None]
        u, v = model.prior(state, action, goal)
        prior_sensors.append(v[0])
        with torch.no_grad():
            expected_gaps.append((v - model.physical(u, state[:, -1], action)).square().mean().sqrt())
        state = model.receive(u, v, state[:, -1], action, goal, observed)

    predicted = model.rollout(state, row["candidate_actions"][None], goal)
    expected_prefix = (torch.stack(prior_sensors) - history[1:]).square().mean()
    expected_candidate = visual_grounding_loss(predicted, row["actual"][None], row["observed"][None]).mean()
    expected_grounding = (2 * expected_prefix + 3 * expected_candidate) / 5
    total, activity, grounding, _, details = objective(model, "ant", row, temperature=.7,
                                                       grounding_weight=.1, return_details=True)

    torch.testing.assert_close(torch.as_tensor(details["prefix_grounding"]), expected_prefix)
    torch.testing.assert_close(torch.as_tensor(details["candidate_grounding"]), expected_candidate)
    assert details["prefix_blocks"] == 2 and details["candidate_blocks"] == 3
    assert not torch.as_tensor(details["prefix_gap_rms"]).requires_grad
    assert not torch.as_tensor(details["prefix_work_rms"]).requires_grad
    torch.testing.assert_close(details["prefix_gap_rms"], torch.stack(expected_gaps))
    received = torch.cat([packed[:, -1] for packed in details["prefix_states"]])
    assert torch.equal(received, history[1:])
    torch.testing.assert_close(grounding, expected_grounding)
    torch.testing.assert_close(total, activity + .1 * expected_grounding)
    expected_gradient, = torch.autograd.grad(expected_grounding, model.sensor_offset, retain_graph=True)
    gradient, = torch.autograd.grad(grounding, model.sensor_offset)
    torch.testing.assert_close(gradient, expected_gradient)
    prefix_only, = torch.autograd.grad(expected_prefix, model.sensor_offset)
    assert abs(prefix_only) > .01


def test_forecast_checkpoint_preserves_objective_and_full_joint_gradients():
    torch.manual_seed(481)
    model = JointPredictiveDynamics(Host(), visual_dim=4).double().train()
    row = row_fixture()
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    values, gradients = [], []
    with sdpa_kernel(SDPBackend.MATH):
        for recompute in (False, True):
            output = objective(model, "ant", row, temperature=.7, grounding_weight=.1,
                               return_details=True, checkpoint_forecast=recompute)
            values.append(output[:4])
            gradients.append(torch.autograd.grad(output[0], parameters))
    for baseline, recomputed in zip(values[0], values[1], strict=True):
        torch.testing.assert_close(recomputed, baseline, rtol=1e-11, atol=1e-12)
    for baseline, recomputed in zip(gradients[0], gradients[1], strict=True):
        torch.testing.assert_close(recomputed, baseline, rtol=1e-11, atol=1e-12)
    assert sum(float(gradient.square().sum()) for gradient in gradients[1]) > 0


def clipping_fixture():
    model = nn.ParameterDict(dict(first=nn.Parameter(torch.zeros(2, dtype=torch.float64)),
                                  second=nn.Parameter(torch.zeros(1, dtype=torch.float64)),
                                  frozen=nn.Parameter(torch.zeros(1), requires_grad=False)))
    model.first.grad = torch.tensor([3., 4.], dtype=torch.float64)
    model.second.grad = torch.tensor([12.], dtype=torch.float64)
    return model


def test_gradient_clipping_reports_unclipped_norm_and_scales_every_trainable_tensor():
    model = clipping_fixture()
    norm = _clip_gradients(model, 6.5)
    assert float(norm) == pytest.approx(13.)
    torch.testing.assert_close(torch.cat((model.first.grad, model.second.grad)),
                               torch.tensor([1.5, 2., 6.], dtype=torch.float64))
    assert model.frozen.grad is None


@pytest.mark.parametrize("failure", [None, float("nan"), float("inf")])
def test_gradient_clipping_detects_disconnected_or_invalid_tensors_before_scaling(failure):
    model = clipping_fixture()
    model.second.grad = None if failure is None else torch.tensor([failure], dtype=torch.float64)
    with pytest.raises((ValueError, RuntimeError, FloatingPointError), match="second|finite|missing|disconnected"):
        _clip_gradients(model, 6.5)
    assert torch.equal(model.first.grad, torch.tensor([3., 4.], dtype=torch.float64))
