import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.stateful_jepa import DualClockJEPA
from general_jepa.ant_hidden_policy import AntHiddenPolicy
from general_jepa.tests.test_stateful_jepa import Host


@pytest.mark.parametrize("mechanism", ["dual", "event"])
def test_clock_boundaries_and_private_branch_isolation(mechanism):
    torch.manual_seed(11)
    model = DualClockJEPA(Host(), visual_dim=4, mechanism=mechanism).double()
    anchor, goal = (torch.randn(1, 6, dtype=torch.double) for _ in range(2))
    actions = torch.randn(1, 2, 2, 2, dtype=torch.double)
    with sdpa_kernel(SDPBackend.MATH):
        root = model.initial(anchor, goal)
        assert root.ticks == 1
        saved = root.hidden.detach().clone()
        prediction = model.rollout(root, actions, goal)
        reordered = model.rollout(root, actions.flip(1), goal).flip(1)
        torch.testing.assert_close(prediction, reordered)
        assert torch.equal(root.hidden, saved)
        issued = model.prior(root, actions[:, 0, 0], goal)
        assert issued.ticks == (2 if mechanism == "dual" else 1)
        actual = model.receive(issued, issued.prediction)
        private_hidden, private_anchor = model._private_block(root.hidden, root.anchor, actions[:, 0, 0], goal)
        torch.testing.assert_close(actual.hidden, private_hidden)
        torch.testing.assert_close(actual.anchor, private_anchor)
        assert actual.ticks == 3
        fact = torch.randn_like(anchor)
        committed = model.receive(issued, fact)
        assert torch.equal(committed.anchor, fact)
        assert torch.equal(root.hidden, saved)
        loss = prediction.square().mean() + committed.hidden.square().mean()
        loss.backward()
        assert model.roles.grad is not None and torch.isfinite(model.roles.grad).all()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_query_is_read_only_and_differentiable_in_actions():
    torch.manual_seed(12)
    model = DualClockJEPA(Host(), visual_dim=4).double()
    model.host.model.level = 1
    anchor, goal = (torch.randn(1, 6, dtype=torch.double) for _ in range(2))
    actions = torch.randn(1, 2, 2, 2, dtype=torch.double, requires_grad=True)
    policy = AntHiddenPolicy(model)
    with sdpa_kernel(SDPBackend.MATH):
        policy.reset(anchor, goal)
        before = policy.public.hidden.clone()
        expected = policy.model.rollout(policy.public, actions, goal, checkpoint_forecast=True)
        gradient, = torch.autograd.grad(expected.square().mean(), actions)
        assert torch.isfinite(gradient).all() and gradient.norm() > 0
        assert torch.equal(policy.public.hidden, before)
        assert policy.public.ticks == 1
        policy.issue(actions[:, 0, 0].detach())
        fact = torch.randn_like(anchor)
        policy.submit(fact)
        assert policy.public.ticks == 3
        assert torch.equal(policy.public.anchor, fact)
