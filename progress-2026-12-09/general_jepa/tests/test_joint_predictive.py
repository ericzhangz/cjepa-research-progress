import pytest
import torch

from general_jepa.stateful_jepa import JointPredictiveDynamics
from general_jepa.tests.test_stateful_jepa import Host


class ScalarDynamics(JointPredictiveDynamics):
    """Embed one exact scalar system in the real packed-token interface."""

    def __init__(self, curvature):
        super().__init__(Host(), visual_dim=4, step_size=.1)
        self.curvature = curvature

    def physical(self, u, anchor, action):
        x = u[:, 0, 0]
        first = .3 * anchor[:, 0] - .2 * action[:, 0] + 1.7 * x + self.curvature * x.square()
        return torch.cat((first[:, None], anchor[:, 1:]), dim=-1)

    def proposals(self, u, anchor, action, goal):
        first = .25 * u[:, 0, 0] + .4 * goal[:, 0] + .2 * anchor[:, 0] + .1 * action[:, 0]
        updated_slot = torch.cat((first[:, None], u[:, 0, 1:]), dim=-1)
        memory = torch.cat((updated_slot[:, None], u[:, 1:]), dim=1)
        return memory, self.physical(u, anchor, action)


def inputs(model):
    anchor = torch.tensor([[.9, .7, -.1, .2, .3, .4]], dtype=torch.float64)
    root = model.initial(anchor)
    root[:, 0, 0] = .5
    root[:, 1, 1] = -.2
    action = torch.tensor([[-.4, .3]], dtype=torch.float64)
    goal = torch.tensor([[.8, -.7, .3, -.1]], dtype=torch.float64)
    return root, anchor, action, goal


def equations(curvature, anchor, action, goal):
    z, a, g = (float(value[0, 0]) for value in (anchor, action, goal))
    m = .4 * g + .2 * z + .1 * a

    def physical(x):
        return .3 * z - .2 * a + 1.7 * x + curvature * x ** 2

    def jacobian(x):
        return 1.7 + 2 * curvature * x

    def evolve(x, v):
        return x - .1 * (.75 * (.75 * x - m) + jacobian(x) * (physical(x) - v))

    return physical, jacobian, evolve


def close(actual, expected):
    torch.testing.assert_close(actual, actual.new_tensor(expected), rtol=1e-12, atol=1e-12)


def test_native_physical_readout_and_full_work_jacobian_ignore_fixed_goal():
    torch.manual_seed(812)
    model = JointPredictiveDynamics(Host(), visual_dim=4).double().eval()
    root, anchor, action, goal = inputs(model)
    u = root[:, :-1].detach().requires_grad_()
    other_goal = -goal
    proposal, physical = model.proposals(u, anchor, action, goal)
    other_proposal, other_physical = model.proposals(u, anchor, action, other_goal)
    assert torch.equal(physical, model.physical(u, anchor, action))
    assert torch.equal(physical, other_physical)
    assert not torch.equal(proposal, other_proposal)
    jacobians = [torch.autograd.functional.jacobian(lambda x: model.proposals(x, anchor, action, g)[1], u)
                 for g in (goal, other_goal)]
    assert jacobians[0].norm() > 0
    assert torch.equal(*jacobians)


def test_two_free_steps_advance_work_and_prediction_synchronously():
    model = ScalarDynamics(curvature=.6).double().eval()
    root, anchor, action, goal = inputs(model)
    physical, _, evolve = equations(.6, anchor, action, goal)
    x0 = float(root[0, 0, 0])
    v0 = physical(x0)
    x1 = evolve(x0, v0)
    v1 = v0
    x2 = evolve(x1, v1)
    v2 = v1 + .1 * (physical(x1) - v1)
    with torch.no_grad():
        work, sensor = model.prior(root, action, goal)
    close(work[0, 0, 0], x2)
    close(sensor[0, 0], v2)
    assert abs(v2 - (v1 + .1 * (physical(x2) - v1))) > 1e-5
    assert torch.equal(work[:, 1:], root[:, 1:-1])
    assert torch.equal(sensor[:, 1:], anchor[:, 1:])


@pytest.mark.parametrize("curvature", [0., .6])
def test_assimilation_arms_obey_exact_finite_step_decomposition(curvature):
    model = ScalarDynamics(curvature).double().eval()
    root, anchor, action, goal = inputs(model)
    u, w = model.prior(root, action, goal)
    observed = w.detach().clone()
    observed[:, 0] += .4
    _, jacobian, evolve = equations(curvature, anchor, action, goal)
    x, w0, y = (float(value.detach().flatten()[0]) for value in (u, w, observed))
    x1_without, x1 = evolve(x, w0), evolve(x, y)
    e = y - w0
    expected = {
        "A": x,
        "N": evolve(x1_without, w0),
        "B": evolve(x1, w0),
        "C": evolve(x1, y),
        "D": evolve(x1, w0) + .1 * jacobian(x) * e,
        "D_star": evolve(x1, w0) + .1 * jacobian(x1_without) * e,
    }
    initial = (u.clone(), w.clone(), anchor.clone(), action.clone(), observed.clone())
    with torch.no_grad():
        arms = model.assimilation_arms(u, w, anchor, action, goal, observed)
        none = model.assimilation_arms(u, w, anchor, action, goal, w)
        clamped = model.clamped_step(u, observed, anchor, action, goal)
    assert set(expected) <= set(arms)
    close(clamped[0, 0, 0], x1)
    for name, value in expected.items():
        close(arms[name][0, 0, 0], value)
        assert torch.equal(arms[name][:, -1], observed)
        assert torch.equal(arms[name][:, 1:-1], u[:, 1:])
        if name != "A":
            torch.testing.assert_close(none[name], none["N"], rtol=1e-12, atol=1e-12)
    for before, after in zip(initial, (u, w, anchor, action, observed), strict=True):
        assert torch.equal(before, after)
    close(arms["C"][0, 0, 0] - arms["D_star"][0, 0, 0], .1 * (jacobian(x1) - jacobian(x1_without)) * e)
    close(arms["D_star"][0, 0, 0] - arms["D"][0, 0, 0], .1 * (jacobian(x1_without) - jacobian(x)) * e)
    if curvature:
        assert abs(expected["C"] - expected["D_star"]) > 1e-3
        assert abs(expected["D_star"] - expected["D"]) > 1e-5
    else:
        torch.testing.assert_close(arms["C"], arms["D"], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(arms["C"], arms["D_star"], rtol=1e-12, atol=1e-12)
    assert abs(expected["C"] - expected["B"]) > 1e-3


def test_fixed_arrival_jacobian_increment_is_goal_independent_after_drift_subtraction():
    model = ScalarDynamics(.6).double().eval()
    root, anchor, action, goal = inputs(model)
    u, w = model.prior(root, action, goal)
    observed = w.detach().clone()
    observed[:, 0] += .4
    with torch.no_grad():
        increments = [model.clamped_step(u, observed, anchor, action, g)
                      - model.clamped_step(u, w, anchor, action, g) for g in (goal, -goal)]
        explicit = model.evidence_step(u, anchor, action, observed - w)
        reanchored = model.clamped_step(u, observed, observed, action, goal)
        original_anchor = model.clamped_step(u, observed, anchor, action, goal)
    _, jacobian, _ = equations(.6, anchor, action, goal)
    close(explicit[0, 0, 0], .1 * jacobian(float(u.detach().flatten()[0])) * .4)
    for difference in increments:
        torch.testing.assert_close(difference, explicit, atol=1e-12, rtol=1e-12)
    assert not torch.equal(reanchored, original_anchor)
