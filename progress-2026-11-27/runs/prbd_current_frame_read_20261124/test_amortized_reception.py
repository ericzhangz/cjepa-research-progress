"""CPU contract tests; synthetic fixtures test wiring, never scientific value."""
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from amortized_reception import AmortizedReceiver
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.p1a.prbd_dino_arrival_native_probe import NativeArrival


class FixtureAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads, self.scale = 6, 64 ** -0.5
        self.qkv, self.proj = nn.Linear(384, 1152), nn.Linear(384, 384)
        self.proj_drop = nn.Identity()


class FixtureBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(384), nn.LayerNorm(384)
        self.attn = FixtureAttention()
        self.mlp = nn.Sequential(nn.Linear(384, 384), nn.GELU(), nn.Linear(384, 384))
        self.ls1, self.ls2 = nn.Identity(), nn.Identity()


class FixtureHost(nn.Module):
    def __init__(self):
        super().__init__()
        vision = nn.Module()
        vision.blocks = nn.ModuleList([FixtureBlock()])
        vision.norm = nn.LayerNorm(384)
        self.encoder = nn.Module()
        self.encoder.base_model, self.encoder.emb_dim = vision, 384
        self.proprio_dim, self.action_dim, self.num_hist = 74, 10, 3
        self.action_encoder = nn.Linear(10, 10)
        self.eval().requires_grad_(False)

    def encode_act(self, actions):
        return self.action_encoder(actions)


class FixtureVisualOp:
    patches = 196
    # Exercise the actual existing native visual write, not a replacement.
    read_visual = NativeArrival.read_visual


class AmortizedReceptionTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(9028)
        self.host, self.op = FixtureHost(), FixtureVisualOp()
        self.receiver = AmortizedReceiver(self.host, self.op)
        self.frames = torch.randn(2, 3, 196, 458)
        self.actions, self.executed = torch.randn(2, 2, 10), torch.randn(2, 10)
        self.goal = torch.randn(2, 196, 458)
        self.cache = dict(vision=self.host.encoder.base_model,
                          tokens=torch.randn(2, 197, 384), patch_start=1)
        with torch.no_grad():
            zero_visual, _ = self.op.read_visual(self.cache, torch.zeros(2, 6, 1, 64))
        self.fact = torch.cat((zero_visual, torch.randn(2, 196, 74)), -1)

    def prepare(self, **changes):
        args = dict(frames=self.frames, history_actions=self.actions, goal_public=self.goal,
                    executed_action=self.executed, remaining_steps=torch.tensor([20, 7]),
                    done=torch.tensor([False, True]))
        args.update(changes)
        return self.receiver.prepare(**args)

    def enable_nonzero_write(self):
        # A fixed structural probe, never a learned fit or selected direction.
        with torch.no_grad():
            self.receiver.W_u.weight.copy_(0.1 * torch.eye(384))
            self.receiver.P_B.weight[:, 384:].normal_(std=0.02)

    def test_only_psi_is_registered_and_native_parameters_remain_frozen(self):
        names = set(dict(self.receiver.named_parameters()))
        self.assertEqual(names, {"P_B.weight", "W_u.weight", "type_embedding.weight",
                                 "age_embedding.weight", "terminal_embedding.weight"})
        self.assertTrue(all(parameter.requires_grad for parameter in self.receiver.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in self.host.parameters()))
        self.assertEqual(set(self.receiver.state_dict()), names)
        self.assertIsNone(self.receiver.W_u.bias)

    def test_zero_anchor_full_public_commit_and_original_crop(self):
        snapshots = [value.clone() for value in (self.frames, self.fact, self.cache["tokens"])]
        prepared = self.prepare()
        committed, gain, details = self.receiver.receive(prepared, self.cache, self.fact, self.executed)
        self.assertTrue(torch.equal(gain, torch.zeros_like(gain)))
        self.assertEqual(committed.shape, (2, 3, 196, 458))
        self.assertTrue(torch.equal(committed[:, :-1], self.frames[:, 1:]))
        self.assertTrue(torch.equal(committed[:, -1], self.fact))
        self.assertTrue(torch.equal(details["formed_public"], self.fact))
        for actual, snapshot in zip((self.frames, self.fact, self.cache["tokens"]), snapshots):
            self.assertTrue(torch.equal(actual, snapshot))

    def test_prepare_is_causal_and_preserves_every_context_modality(self):
        self.enable_nonzero_write()
        self.assertEqual(set(inspect.signature(self.receiver.prepare).parameters),
                         {"frames", "history_actions", "goal_public", "executed_action",
                          "remaining_steps", "done"})
        prepared = self.prepare()
        self.assertEqual(prepared.keys.shape, (2, 6, 4 * 196, 64))
        key_snapshot, value_snapshot = prepared.keys.clone(), prepared.values.clone()
        changes = []
        altered = self.frames.clone()
        altered[:, 0, -1, -1] += 1
        changes.append(dict(frames=altered))
        altered = self.goal.clone()
        altered[:, -1, -1] += 1
        changes.append(dict(goal_public=altered))
        changes.extend((dict(history_actions=self.actions + 0.2),
                        dict(executed_action=self.executed + 0.2),
                        dict(remaining_steps=torch.tensor([19, 6])),
                        dict(done=torch.tensor([True, False]))))
        for change in changes:
            with self.subTest(field=next(iter(change))):
                other = self.prepare(**change)
                self.assertGreater(float((other.keys - prepared.keys).abs().max()), 0)
        # Facts arrive only after K/V exist, and finish never writes that cache.
        self.receiver.finish(prepared, self.fact, self.executed)
        self.receiver.finish(prepared, self.fact + 0.1, self.executed)
        self.assertTrue(torch.equal(prepared.keys, key_snapshot))
        self.assertTrue(torch.equal(prepared.values, value_snapshot))

    def test_full_factual_patch_proprio_and_executed_action_reach_query(self):
        self.enable_nonzero_write()
        prepared = self.prepare()
        original = self.receiver.finish(prepared, self.fact, self.executed)
        for channel in (0, 457):
            altered = self.fact.clone()
            altered[:, -1, channel] += 3
            changed = self.receiver.finish(prepared, altered, self.executed)
            self.assertGreater(float((changed - original).abs().max()), 0)
        # The final action contributes to both the pre-arrival context and the
        # factual query. It cannot be replaced after that context was prepared.
        with self.assertRaisesRegex(ValueError, "same action"):
            self.receiver.finish(prepared, self.fact, self.executed + 0.1)
        new_prepared = self.prepare(executed_action=self.executed + 0.1)
        changed = self.receiver.finish(new_prepared, self.fact, self.executed + 0.1)
        self.assertGreater(float((changed - original).abs().max()), 0)

    def test_current_write_changes_visual_only_and_has_no_retained_gain(self):
        self.enable_nonzero_write()
        snapshot = self.fact.clone()
        committed, gain, _ = self.receiver.receive(self.prepare(), self.cache, self.fact, self.executed)
        self.assertGreater(float(gain.abs().max()), 0)
        self.assertGreater(float((committed[:, -1, :, :384] - self.fact[..., :384]).abs().max()), 0)
        self.assertTrue(torch.equal(committed[:, -1, :, 384:], self.fact[..., 384:]))
        self.assertTrue(torch.equal(self.fact, snapshot))
        self.assertFalse(any(name in self.receiver.__dict__ for name in ("frames", "state", "gain", "memory")))

    def test_later_actual_receipt_backpropagates_through_earlier_receipt(self):
        self.enable_nonzero_write()
        initial = self.frames.clone().requires_grad_(True)
        frames_one, gain_one, _ = self.receiver.receive(self.prepare(frames=initial), self.cache,
                                                       self.fact, self.executed)
        gain_one.retain_grad()
        next_executed = self.executed + 0.3
        next_history = torch.cat((self.actions[:, 1:], self.executed[:, None]), 1)
        prepared_two = self.prepare(frames=frames_one, history_actions=next_history,
                                    executed_action=next_executed, remaining_steps=torch.tensor([19, 6]))
        frames_two, _, _ = self.receiver.receive(prepared_two, self.cache, self.fact, next_executed)
        cotangent = torch.sin(torch.arange(196 * 384)).reshape(1, 196, 384)
        (frames_two[:, -1, :, :384] * cotangent).sum().backward()
        self.assertTrue(torch.isfinite(gain_one.grad).all())
        self.assertGreater(float(gain_one.grad.norm()), 0)
        self.assertGreater(float(initial.grad.norm()), 0)
        self.assertGreater(float(self.receiver.P_B.weight.grad.norm()), 0)
        self.assertTrue(all(parameter.grad is None for parameter in self.host.parameters()))

    def test_batch_matches_individual_and_short_window_grows_before_crop(self):
        self.enable_nonzero_write()
        batch_gain = self.receiver.finish(self.prepare(), self.fact, self.executed)
        for index in range(2):
            prepared = self.receiver.prepare(self.frames[index:index + 1], self.actions[index:index + 1],
                                             self.goal[index:index + 1], self.executed[index:index + 1],
                                             [20, 7][index], [False, True][index])
            gain = self.receiver.finish(prepared, self.fact[index:index + 1], self.executed[index:index + 1])
            torch.testing.assert_close(gain, batch_gain[index:index + 1], rtol=1e-5, atol=1e-6)
        short = self.prepare(frames=self.frames[:, :1], history_actions=self.actions[:, :0],
                             goal_public=self.goal[:1, None])
        committed, _, _ = self.receiver.receive(short, self.cache, self.fact, self.executed[:, None])
        self.assertEqual(committed.shape, (2, 2, 196, 458))
        self.assertTrue(torch.equal(committed[:, 0], self.frames[:, 0]))

    def test_malformed_primary_inputs_fail_fast(self):
        for change in (dict(history_actions=self.actions[:, :1]),
                       dict(frames=self.frames[..., :384]),
                       dict(goal_public=self.goal[:, :1]),
                       dict(remaining_steps=-1), dict(remaining_steps=0.5), dict(done=1)):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self.prepare(**change)
        with self.assertRaises(ValueError):
            self.receiver.finish(self.prepare(), self.fact[..., :384], self.executed)
        with self.assertRaises(TypeError):
            self.receiver.prepare(self.frames, self.actions, self.goal, self.executed,
                                  remaining_steps=20, done=False, future_actions=self.executed)


if __name__ == "__main__":
    unittest.main()
