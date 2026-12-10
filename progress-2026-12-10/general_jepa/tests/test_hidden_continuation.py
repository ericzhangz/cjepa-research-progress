from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.ant_hidden_policy import AntHiddenPolicy
from general_jepa.stateful_jepa import HiddenContinuationJEPA, PendingTransition
from general_jepa.tests.test_stateful_jepa import Host


def _model(mechanism="incremental"):
    torch.manual_seed(102)
    return HiddenContinuationJEPA(Host(), visual_dim=4, mechanism=mechanism).double()


def test_fixed_fact_differential_and_actual_replay():
    model = _model()
    with sdpa_kernel(SDPBackend.MATH):
        z, g, y = (torch.randn(1, 6, dtype=torch.double) for _ in range(3))
        a = torch.randn(1, 2, dtype=torch.double)
        issued = model.prior(model.initial(z), a, g)
        p = issued.hidden.detach().requires_grad_()

        def predict(hidden):
            return model.physical(hidden, z, a)

        def cached(hidden):
            return replace(issued, hidden=hidden, prediction=predict(hidden))

        def gain(hidden):
            jacobian = model.observation_jacobian(cached(hidden))
            return torch.linalg.solve(
                jacobian @ jacobian.mT + torch.eye(6, dtype=torch.double), jacobian
            ).mT

        direction = torch.randn_like(p)
        epsilon = 1e-5
        jacobian = model.observation_jacobian(cached(p))
        torch.testing.assert_close(
            jacobian, torch.autograd.functional.jacobian(predict, p).reshape(1, 6, -1)
        )
        e = y - predict(p)
        L = gain(p)
        dL = (gain(p + epsilon * direction) - gain(p - epsilon * direction)) / (2 * epsilon)
        flat = direction.flatten(1)[..., None]
        analytic = direction.flatten(1) - (L @ jacobian @ flat).squeeze(-1) + (dL @ e[..., None]).squeeze(-1)
        numerical = (model.receive(cached(p + epsilon * direction), y).hidden
                     - model.receive(cached(p - epsilon * direction), y).hidden).flatten(1) / (2 * epsilon)
        torch.testing.assert_close(numerical, analytic, rtol=2e-6, atol=2e-8)

        received = model.receive(cached(p), y)
        displacement = (received.hidden - p).flatten(1)
        linear_residual = (jacobian @ displacement[..., None]).squeeze(-1) - e
        torch.testing.assert_close(
            displacement + (jacobian.mT @ linear_residual[..., None]).squeeze(-1),
            torch.zeros_like(displacement), atol=1e-12, rtol=0,
        )
        assert linear_residual.norm() <= e.norm()
        actual_residual = predict(received.hidden) - y
        assert not torch.equal(actual_residual, linear_residual)


def test_private_reads_do_not_commit_and_fact_does_not_repeat_native_proposal():
    model = _model()
    z, g, y = (torch.randn(2, 6, dtype=torch.double) for _ in range(3))
    a = torch.randn(2, 2, dtype=torch.double)
    root = model.initial(z)
    snapshot = root.hidden.detach().clone()
    actions = torch.randn(2, 2, 2, 2, dtype=torch.double)
    with sdpa_kernel(SDPBackend.MATH), torch.no_grad():
        with patch.object(model, "_run_blocks", wraps=model._run_blocks) as calls:
            issued = model.prior(root, a, g)
            assert calls.call_count == 2
            received = model.receive(issued, y)
            changed_goal = model.receive(replace(issued, goal=-g), y)
            zero_residual = model.receive(issued, issued.prediction.detach())
            assert calls.call_count == 2
        assert torch.equal(received.hidden, changed_goal.hidden)
        assert torch.equal(received.anchor, y)
        assert torch.equal(zero_residual.hidden, issued.hidden)
        jacobian = model.observation_jacobian(issued)
        for index in range(len(z)):
            solo = model.prior(model.initial(z[index:index + 1]), a[index:index + 1], g[index:index + 1])
            torch.testing.assert_close(jacobian[index], model.observation_jacobian(solo)[0])
        branch = model.rollout(root, actions, g)
        torch.testing.assert_close(model.rollout(root, actions.flip(1), g).flip(1), branch)
        assert torch.equal(root.hidden, snapshot) and torch.equal(root.anchor, z)


@pytest.mark.parametrize("mechanism", ["incremental", "joint"])
def test_feedback_and_later_native_score_backpropagate_to_preparation(mechanism):
    model = _model(mechanism)
    z, g, y = (torch.randn(1, 6, dtype=torch.double) for _ in range(3))
    a = torch.randn(1, 2, dtype=torch.double)
    actions = torch.randn(1, 2, 3, 2, dtype=torch.double)
    with sdpa_kernel(SDPBackend.MATH):
        root = model.initial(z)
        issued = model.prior(root, a, g)
        assert isinstance(issued, PendingTransition)
        state = model.receive(issued, y)
        y2 = torch.randn_like(y)
        state = model.receive(model.prior(state, -a, g), y2)
        paths = model.rollout(state, actions, g, checkpoint_forecast=True)
        scores = (paths[..., -2:, :] - g).square().sum(dim=(-1, -2))
        loss = (-scores).softmax(1)[0, 1]
        upstream, = torch.autograd.grad(loss, issued.hidden, retain_graph=True)
        assert upstream.norm() > 0
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all()
                   for p in model.parameters() if p.requires_grad)
        assert model.native.transformer.layers[0].attn.to_qkv.up.grad.norm() > 0


def test_paired_goal_access_uses_same_facts_and_keeps_planner_action_gradients():
    model = _model("recurrent")
    host_model = model.host.model
    host_model.level = 0
    host_model.criterion = lambda info: (
        info["predicted_embed_0"][..., -2:, :] - info["goal_embed_0"]
    ).square().sum((-1, -2))
    early, late = AntHiddenPolicy(model), AntHiddenPolicy(model, timing="late")
    anchor, goal, observed = (torch.randn(1, 6, dtype=torch.double) for _ in range(3))
    issued = torch.randn(1, 2, dtype=torch.double)
    actions = torch.randn(1, 2, 1, 2, dtype=torch.double, requires_grad=True)
    with sdpa_kernel(SDPBackend.MATH):
        for policy in (early, late):
            policy.reset(anchor, goal)
            policy.issue(issued)
        assert early.pending.hidden.shape == late.pending.hidden.shape
        assert torch.equal(early.pending.goal, goal)
        assert torch.equal(late.pending.goal, anchor)
        with patch.object(model, "observation_jacobian", side_effect=AssertionError("unneeded Jacobian")):
            for policy in (early, late):
                prepared = policy.pending.hidden
                policy.submit(observed)
                assert torch.equal(policy.public.hidden, prepared)
                assert torch.equal(policy.public.anchor, observed)
                original = policy.public.hidden.clone()
                info = {}
                scores = policy.get_cost(info, actions)
                assert torch.equal(info["goal_embed_0"].flatten(0, 2), goal)
                gradient, = torch.autograd.grad(scores.sum(), actions)
                assert gradient.isfinite().all() and gradient.norm() > 0
                assert torch.equal(policy.public.hidden, original)
