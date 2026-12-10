from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from torch import nn

from general_jepa.stateful_jepa import LoRALinear, StatefulJEPA
from general_jepa.train_stateful_jepa import objective


path = Path(__file__).resolve().parents[2] / "research_sources_2026-11-03/lewm_representation/code/module.py"
spec = spec_from_file_location("stateful_test_native_blocks", path)
native = module_from_spec(spec)
spec.loader.exec_module(native)


class Host(nn.Module):
    latent_dim, action_dim = 6, 2

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.predictor = native.ARPredictor(num_frames=3, depth=2, heads=2, mlp_dim=12,
                                                 input_dim=6, hidden_dim=6, dim_head=3)
        self.model.pred_proj = nn.Identity()
        self.action_embedding = nn.Linear(2, 6)
        self.encoder = nn.Linear(7, self.latent_dim)
        # Use nonzero pretrained-style gates, as found in released checkpoints.
        for block in self.model.predictor.transformer.layers:
            nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.2)
            nn.init.ones_(block.adaLN_modulation[-1].bias)


def build():
    torch.manual_seed(812)
    return StatefulJEPA(Host(), visual_dim=4)


def test_only_lora_and_roles_train_and_zero_lora_preserves_projection():
    model = build().train()
    names = [name for name, value in model.named_parameters() if value.requires_grad]
    assert len(names) == 9
    assert all(name == "roles" or name.endswith((".up", ".down")) for name in names)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            x = torch.randn(3, 4, module.base.in_features)
            assert torch.equal(module(x), module.base(x))
    assert not model.host.training


def test_one_state_vision_exact_and_prior_observation_and_goal_all_reach_memory():
    model = build()
    measured, action, goal = torch.randn(3, 6), torch.randn(3, 2), torch.randn(3, 4)
    root = model.initial(measured)
    assert root.shape == (3, 3, 6)
    prior = model.unfold(root, action, goal)
    observed = torch.randn_like(measured, requires_grad=True)
    posterior = model.assimilate(prior, observed, goal)
    assert torch.equal(posterior[:, -1], observed)
    assert not torch.equal(posterior[:, :-1], model.assimilate(prior, observed, goal + 1)[:, :-1])
    assert not torch.equal(posterior[:, :-1], model.assimilate(prior + 1, observed, goal)[:, :-1])
    evidence = torch.autograd.grad(posterior[:, :-1].square().sum(), observed)[0]
    assert evidence.norm() > 0
    assert not torch.equal(prior[:, -1], model.unfold(root, action, goal + 1)[:, -1])


def test_private_rollout_isolated_and_task_loss_reaches_shared_attention():
    model = build().train()
    history = torch.randn(3, 6)
    state, goal = model.initial(history[:1]), torch.randn(1, 4)
    branches = torch.randn(1, 2, 5, 2)
    before = state.clone()
    native_trajectory = model.rollout(state, branches, goal)
    swapped = model.rollout(state, branches.flip(1), goal)
    torch.testing.assert_close(native_trajectory, swapped.flip(1))
    assert torch.equal(state, before)
    row = dict(goal=goal[0], history_latents=history, history_actions=torch.randn(2, 2),
               candidate_actions=branches[0], cost=torch.tensor([0., 1.]), actual=torch.randn(2, 5, 6),
               observed=torch.ones(2, 5, dtype=torch.bool))
    _, activity, _, _ = objective(model, "ant", row, temperature=1., grounding_weight=0.1)
    activity.backward()
    block = model.native.transformer.layers[0]
    assert block.attn.to_qkv.up.grad.norm() > 0
    assert block.attn.to_qkv.base.weight.grad is None
    assert model.host.action_embedding.weight.grad is None
    assert model.host.encoder.weight.grad is None
