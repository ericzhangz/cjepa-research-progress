"""The query control keeps the entire private computation and the real recurrence."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn import functional as F

from general_jepa.full_activity_adjoint import leave_one_out, logged_clock_objective
from general_jepa.stateful_jepa import DualClockJEPA
from general_jepa.tests.test_stateful_jepa import Host
from general_jepa.tests.test_full_activity_adjoint import _episode, _model


def test_frozen_menu_reuse_requires_full_query_and_advances_randomness():
    from general_jepa.fourroom_full_activity import _ranked_menu

    class Released:
        fourroom = True

        def __init__(self):
            self.host = torch.nn.Linear(2, 2)
            self.host.model = self.model = torch.nn.Linear(2, 2)
            self.rng = torch.Generator().manual_seed(42)
            self.solves = 0

        def solve(self, pixels, proprio, goal, raw, *, portfolio):
            self.solves += 1
            assert portfolio == "activity_ranked" and torch.is_grad_enabled()
            actions = torch.rand((8, 23, 10), generator=self.rng)
            return dict(actions=actions, sampler_after=self.rng_state())

        def rng_state(self):
            return self.rng.get_state()

        def set_rng_state(self, s):
            self.rng.set_state(s)

    planner = Released()
    pixels, cache = np.zeros((2, 2, 3), np.uint8), {}
    goal = dict(pixels=pixels, xy=np.zeros(2))
    rng = planner.rng_state()
    first, hit, sec = _ranked_menu(planner, pixels, goal, 0, cache)
    assert not hit
    assert not _ranked_menu(planner, pixels, goal, 0, cache)[1]
    planner.set_rng_state(rng)
    copy, hit, elapsed = _ranked_menu(planner, pixels.copy(), goal, 0, cache)
    assert hit and copy is first and elapsed == sec and planner.solves == 2
    assert torch.equal(planner.rng_state(), first["sampler_after"])
    for p, g, raw in [(pixels+1, goal, 0), (pixels, dict(goal, pixels=pixels+1), 0), (pixels, goal, 10)]:
        planner.set_rng_state(rng)
        assert not _ranked_menu(planner, p, g, raw, cache)[1]
    planner.model = SimpleNamespace()
    with pytest.raises(ValueError):
        _ranked_menu(planner, pixels, goal, 0, cache)


def model_with_work():
    torch.manual_seed(17)
    model = DualClockJEPA(Host(), 4, mix_scope="shared").double().eval()
    with torch.no_grad():
        for layer in model.native.transformer.layers:
            layer.adaLN_modulation[1].up.normal_(std=.1)
    return model


def test_work_is_inside_adaln_and_private_control_preserves_all_query_calls():
    model = model_with_work()
    anchor, goal, fact = torch.randn(3, 2, 6, dtype=torch.double)
    acts = torch.randn(2, 3, 2, 2, dtype=torch.double)
    layer = model.native.transformer.layers[0]
    module = layer.adaLN_modulation
    base = model.initial(anchor, goal)
    old = model.rollout(base, acts, goal)
    disabled = deepcopy(model)
    disabled.mix_scope = "static"
    assert torch.equal(old, disabled.rollout(disabled.initial(anchor, goal), acts, goal))
    with torch.no_grad():
        for block in model.native.transformer.layers:
            block.adaLN_modulation.mix.normal_(std=.1)
    work = layer.norm1(base.hidden).mean(1)
    cond = torch.randn(2, 1, 6, dtype=torch.double)
    x = F.silu(cond)
    u = F.linear(x, module[1].down)
    inc = torch.einsum("ijn,bn,btj->bti", module.mix, work, u)
    expected = module[1].base(x) + F.linear(u+inc, module[1].up)
    torch.testing.assert_close(module((cond.expand(-1, 3, -1), work)), expected.expand(-1, 3, -1))
    query, no_post = deepcopy(model), deepcopy(model)
    query.mix_scope, no_post.mix_scope = "query", "initial_query"
    root = model.initial(anchor, goal)
    saved = root.hidden.clone()
    assert torch.equal(no_post.initial(anchor, goal).hidden, saved)
    assert torch.equal(query.initial(anchor, goal).hidden, base.hidden)
    p = model.prior(root, acts[:, 0, 0], goal)
    assert torch.equal(p.prediction, model.prior(root, acts[:, 0, 0], -goal).prediction)
    assert torch.equal(p.prediction, model.physical(root.hidden, anchor, acts[:, 0, 0]))
    q = query.prior(root, acts[:, 0, 0], goal)
    torch.testing.assert_close(q.prediction, disabled.prior(root, acts[:, 0, 0], goal).prediction)
    received, control = model.receive(p, fact), query.receive(q, fact)
    assert torch.equal(received.anchor, fact) and not torch.equal(received.hidden, control.hidden)
    assert torch.equal(no_post.receive(no_post.prior(root, acts[:, 0, 0], goal), fact).hidden, control.hidden)
    assert not torch.equal(model.receive(p, p.prediction).hidden, saved)
    a, b = model.rollout(root, acts, goal), query.rollout(root, acts, goal)
    assert torch.equal(a, b) and not torch.equal(b, disabled.rollout(root, acts, goal))
    torch.testing.assert_close(a, query.rollout(root, acts.flip(1), goal).flip(1))
    torch.testing.assert_close(a[:, 0, 0], p.prediction)
    assert torch.equal(root.hidden, saved)


def reference(model, episodes):
    terms, truth = [], []
    for ep, adv in zip(episodes, leave_one_out(episodes), strict=True):
        g = ep["goal"][None]
        state = model.initial(ep["initial_anchor"][None], g)
        by_block = {d["block_index"]: d for d in ep["decisions"]}
        weight = 1.
        for i, block in enumerate(ep["blocks"]):
            if i in by_block:
                d = by_block[i]
                pred = model.rollout(state, d["candidates"][None], g)[0]
                tail = pred[:, -2:]
                score = (tail - g).square().sum((-1, -2))
                q = (-score/(tail.size(1)*g.size(1))).softmax(0)
                pi = .7*q + .1/len(q) + q.new_tensor([.2,0.,0.])
                a, mu = d["selected_index"], d["probabilities"]
                weight = weight * pi[a] / (mu[a]/mu.sum())
                truth.extend((pred[d["probe_indices"]]-d["probe_observations"]).square().mean(-1).flatten())
            if block["observed"] is not None:
                pending = model.prior(state, block["action"][None], g)
                actual = block["observed"][None]
                truth.append((pending.prediction-actual).square().mean())
                state = model.receive(pending, actual)
        terms.append(adv*(weight-1))
    return torch.stack(terms).mean(), torch.stack(truth).mean()


@pytest.mark.parametrize("scope", ["shared", "query", "static"])
def test_complete_activity_and_all_gradients_match_direct_product(scope):
    with sdpa_kernel(SDPBackend.MATH):
        model = model_with_work() if scope != "static" else DualClockJEPA(Host(), 4, lora_rank=5).double()
        if scope != "static":
            model.mix_scope = scope
            for block in model.native.transformer.layers:
                torch.nn.init.normal_(block.adaLN_modulation.mix, std=.01)
        behavior = _model()
        episodes = [_episode(behavior, i, success=i==0) for i in range(4)]
        for ep in episodes:
            for d in ep["decisions"]:
                d["temperature"] = min(2, d["candidates"].size(1))*6
        episodes[0]["blocks"][-1]["observed"] = None
        episodes[1]["decisions"].pop()
        episodes[1]["blocks"].pop()
        expected = reference(model, episodes)
        act, phys, initial, info = logged_clock_objective(model, episodes)
        assert info["actual_count"] == 10 and info["decisions"] == 7
        parameters = [p for p in model.parameters() if p.requires_grad]
        assert torch.autograd.grad(act, initial, retain_graph=True)[0].norm() > 0
        for value, target in zip((act, phys), expected, strict=True):
            torch.testing.assert_close(value, target, rtol=1e-10, atol=1e-12)
            actual_g = torch.autograd.grad(value, parameters, retain_graph=True)
            target_g = torch.autograd.grad(target, parameters, retain_graph=True)
            for x,y in zip(actual_g, target_g, strict=True):
                torch.testing.assert_close(x,y, rtol=1e-8, atol=1e-11)
        episodes[0]["decisions"][0]["probabilities"][0] = 0
        with pytest.raises(ValueError):
            logged_clock_objective(model, episodes)
