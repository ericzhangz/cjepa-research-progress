"""Focused CPU contracts for the current shared conditional native response."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

import public_pusht_host as public
from conditional_response import (NativeConditionalResponse,
                                  native_expected_goal_cost, physical_calibration_loss,
                                  prefix_attention_mask, prepend_actual_event)
from public_pusht_visual_arrival import forecast_from_committed


class TinyEncoder(nn.Module):
    emb_dim = 4
    patch_size = 1

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(1))


class ConditionalResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.imports = public.offline_author_imports()
        cls.imports.__enter__()
        from models.visual_world_model import VWorldModel
        from models.vit import ViTPredictor
        from models.proprio import ProprioceptiveEmbedding
        cls.world_class, cls.predictor_class, cls.embedding_class = VWorldModel, ViTPredictor, ProprioceptiveEmbedding
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        cls.imports.__exit__(None, None, None)

    def setUp(self):
        torch.manual_seed(7)
        host = self.world_class(
            16, TinyEncoder(), self.embedding_class(in_chans=2, emb_dim=3),
            self.embedding_class(in_chans=2, emb_dim=2),
            predictor=self.predictor_class(num_patches=2, num_frames=3, dim=9,
                                           depth=2, heads=2, dim_head=4, mlp_dim=12,
                                           dropout=0., emb_dropout=0.),
            num_hist=3, proprio_loss_weight=.5)
        host.eval()
        self.response = NativeConditionalResponse(host).eval()
        self.host = host
        self.frames = torch.randn(1, 3, 2, 7, requires_grad=True)
        self.history = torch.randn(1, 2, 2)
        self.actions = torch.randn(1, 4, 2)
        self.fact = torch.randn(1, 2, 7)

    def test_empty_is_original_output_and_gradient_with_checkpoint(self):
        native, tokens = forecast_from_committed(self.host, self.frames, self.history, self.actions)
        parameter = self.host.predictor.transformer.layers[0][0].to_qkv.weight
        expected_grad = torch.autograd.grad(tokens.square().mean(), (self.frames, parameter))
        original_method = self.host.predictor.transformer.forward
        with patch("conditional_response.forecast_from_committed", wraps=forecast_from_committed) as called:
            response = self.response(self.frames, self.history, self.actions)
        self.assertEqual(called.call_count, 1)
        self.assertEqual(self.host.predictor.transformer.forward, original_method)
        self.assertTrue(torch.equal(response.tokens, tokens))
        self.assertTrue(torch.equal(response.trajectory["visual"], native["visual"]))
        actual_grad = torch.autograd.grad(response.tokens.square().mean(), (self.frames, parameter))
        for actual, expected in zip(actual_grad, expected_grad):
            self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(response.mean["proprio"], response.future_tokens[:, :, 0, 4:7]))

    def test_m6_shared_blocks_match_explicit_attention_and_keep_native_positions(self):
        encoded = self.host.encode_act(torch.cat((self.history, self.actions[:, :1]), 1))
        window = torch.cat((self.frames, encoded[:, :, None].expand(-1, -1, 2, -1)), -1)
        conditions = ((1, self.fact),)
        response = self.response.predict_conditional_window(window, self.actions, conditions)
        prefix = self.response._prefix(self.actions, conditions, 0)
        native = window.flatten(1, 2) + self.host.predictor.pos_embedding[:, :6]
        value = torch.cat((prefix, native), 1)
        for attention, feedforward in self.host.predictor.transformer.layers:
            mask = prefix_attention_mask(attention.bias, prefix.shape[1], native.shape[1])
            b, n, _ = value.shape
            q, k, v = [part.reshape(b, n, attention.heads, -1).transpose(1, 2)
                       for part in attention.to_qkv(attention.norm(value)).chunk(3, -1)]
            weights = ((q @ k.transpose(-2, -1)) * attention.scale).masked_fill(~mask, -torch.inf).softmax(-1)
            attended = attention.to_out((weights @ v).transpose(1, 2).reshape(b, n, -1))
            value = value + attended
            value = value + feedforward(value)
        value = self.host.predictor.transformer.norm(value)[:, prefix.shape[1]:].unflatten(1, (3, 2))
        torch.testing.assert_close(response, value, rtol=1e-5, atol=1e-6)
        self.assertIs(self.response.host.predictor, self.host.predictor)

    def test_m6_prefix_cannot_read_native_and_native_mask_is_unchanged(self):
        attention = self.host.predictor.transformer.layers[0][0]
        mask = prefix_attention_mask(attention.bias, 6, 6)
        self.assertTrue(torch.equal(mask[..., 6:, 6:], attention.bias.bool()))
        self.assertFalse(mask[..., :6, 6:].any())
        self.assertTrue(mask[..., 6:, :6].all())
        value = torch.randn(1, 12, 9)
        changed = torch.cat((value[:, :6], 100 * torch.randn_like(value[:, 6:])), 1)
        original = self.response._attention(attention, value, mask)
        altered = self.response._attention(attention, changed, mask)
        self.assertTrue(torch.equal(original[:, :6], altered[:, :6]))

    def test_complete_action_blocks_conditions_and_negative_lags_survive_rollout(self):
        prefix = self.response._prefix(self.actions, ((1, self.fact),), 0)
        descriptor = prefix[:, :4] - self.response.prefix_type.weight[0]
        descriptor = descriptor - self.response._relative_time([1, 2, 3, 4], descriptor)
        torch.testing.assert_close(descriptor[..., 7:], self.host.encode_act(self.actions))
        self.assertEqual(prefix.shape[1], 4 + 2)
        with patch.object(self.response, "_relative_time", wraps=self.response._relative_time) as times:
            response = self.response(self.frames, self.history, self.actions, ((1, self.fact),))
        self.assertIn([-2], [call.args[0] for call in times.call_args_list])
        self.assertEqual(response.tokens.shape, (1, 7, 2, 9))
        gradient = torch.autograd.grad(response.mean["visual"].square().mean(), self.frames)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.norm().item(), 0)

    def test_checkpoint_preserves_conditional_output_and_sequential_gradient(self):
        conditions = ((1, self.fact), (2, self.fact + 1))
        checkpointed = self.response(self.frames, self.history, self.actions, conditions)
        expected = torch.autograd.grad(checkpointed.tokens.square().mean(), self.frames)[0]
        self.response.checkpoint_blocks = False
        plain = self.response(self.frames, self.history, self.actions, conditions)
        actual = torch.autograd.grad(plain.tokens.square().mean(), self.frames)[0]
        self.assertTrue(torch.equal(plain.tokens, checkpointed.tokens))
        self.assertTrue(torch.equal(actual, expected))

    def test_author_private_proprio_recurrence_keeps_every_patch(self):
        calls = []

        def predict(window, actions, conditions, *, advance):
            calls.append(window.clone())
            output = window * 0
            output[:, -1, :, 4:7] = torch.tensor([[[1., 2., 3.], [7., 8., 9.]]])
            return output

        with patch.object(self.response, "predict_conditional_window", side_effect=predict):
            self.response(self.frames, self.history, self.actions, ((1, self.fact),))
        torch.testing.assert_close(calls[1][:, -1, :, 4:7], torch.tensor([[[1., 2., 3.], [7., 8., 9.]]]))

    def test_m7_matches_actual_expected_cost_and_patch0_proprio(self):
        outcomes_v = torch.tensor([[[[1., 3.], [2., 6.]]], [[[3., 7.], [4., 8.]]]])
        outcomes_p = torch.tensor([[[2., 4.]], [[6., 8.]]])
        mean = {"visual": outcomes_v.mean(0, keepdim=True), "proprio": outcomes_p.mean(0, keepdim=True)}
        moment = {"visual": outcomes_v.square().mean(-1).mean(0, keepdim=True),
                  "proprio": outcomes_p.square().mean(-1).mean(0, keepdim=True)}
        goal = {"visual": torch.ones(1, 1, 2, 2), "proprio": torch.zeros(1, 1, 2)}
        cost = native_expected_goal_cost(mean, moment, goal, .5)
        actual = (outcomes_v - goal["visual"]).square().mean((0, 2, 3)) + .5 * outcomes_p.square().mean((0, 2))
        torch.testing.assert_close(cost["total"][0], actual)
        point_score = (mean["visual"] - goal["visual"]).square().mean((-2, -1)) + .5 * mean["proprio"].square().mean(-1)
        self.assertGreater((cost["total"] - point_score).item(), 0)
        prediction = self.response(self.frames, self.history, self.actions)
        self.assertTrue(torch.all(prediction.moments["visual"] > prediction.mean["visual"].square().mean(-1)))
        expected_p = prediction.mean["proprio"].square().mean(-1) + nn.functional.softplus(
            self.response.proprio_moment(prediction.future_tokens[:, :, 0]).squeeze(-1))
        self.assertTrue(torch.equal(prediction.moments["proprio"], expected_p))

    def test_nonzero_moment_heads_are_consistent_across_empty_query_horizons(self):
        with torch.no_grad():
            nn.init.normal_(self.response.visual_moment.weight, std=.1)
            nn.init.normal_(self.response.proprio_moment.weight, std=.1)
        short = self.response(self.frames, self.history, self.actions[:, :1])
        long = self.response(self.frames, self.history, self.actions)
        goal = {"visual": self.fact[:, None, :, :4], "proprio": self.fact[:, None, 0, 4:7]}
        for name in short.mean:
            self.assertTrue(torch.equal(short.mean[name], long.mean[name][:, :1]))
            self.assertTrue(torch.equal(short.moments[name], long.moments[name][:, :1]))
        short_cost, long_cost = short.expected_goal_cost(goal, .5), long.expected_goal_cost(goal, .5)
        for name in short_cost:
            self.assertTrue(torch.equal(short_cost[name], long_cost[name][:, :1]))
        # The author's returned private tokens still contain its next-action
        # replacement; consistency was restored by reading raw predictions.
        self.assertFalse(torch.equal(short.future_tokens[..., 7:], long.future_tokens[:, :1, ..., 7:]))

    def test_terminal_scores_and_gradients_preserve_the_fitted_full_token_objective(self):
        with torch.no_grad():
            nn.init.normal_(self.response.visual_moment.weight, std=.1)
            nn.init.normal_(self.response.proprio_moment.weight, std=.1)
        goal = {"visual": self.fact[:, None, :, :4], "proprio": self.fact[:, None, 0, 4:7]}
        parameter = self.host.predictor.transformer.layers[0][0].to_qkv.weight
        parameters = (self.frames, parameter, self.response.visual_moment.weight,
                      self.response.proprio_moment.weight)
        for conditions in ((), ((1, self.fact),)):
            prediction = self.response(self.frames, self.history, self.actions, conditions)
            endpoint = prediction.future_tokens
            original_moments = {"visual": prediction.mean["visual"].square().mean(-1)
                                + nn.functional.softplus(self.response.visual_moment(endpoint).squeeze(-1)),
                                "proprio": prediction.mean["proprio"].square().mean(-1)
                                + nn.functional.softplus(self.response.proprio_moment(endpoint[:, :, 0]).squeeze(-1))}
            # Preserve the old full-H linear-projection geometry before taking
            # its terminal readout, exactly as the frozen fit did.
            old_cost = native_expected_goal_cost(prediction.mean, original_moments, goal, .5)["total"][:, -1:]
            new_cost = prediction.expected_goal_cost(goal, .5)["total"][:, -1:]
            self.assertTrue(torch.equal(old_cost, new_cost))
            old_grad = torch.autograd.grad(old_cost.square().mean(), parameters, retain_graph=True)
            new_grad = torch.autograd.grad(new_cost.square().mean(), parameters)
            for original, corrected in zip(old_grad, new_grad):
                self.assertTrue(torch.equal(original, corrected))

    def test_raw_trace_retains_pre_replacement_predictions_without_changing_author_tokens(self):
        original_trajectory, original_tokens = forecast_from_committed(
            self.host, self.frames, self.history, self.actions)
        trace = []
        trajectory, tokens = forecast_from_committed(
            self.host, self.frames, self.history, self.actions, prediction_trace=trace)
        self.assertEqual(len(trace), self.actions.shape[1])
        self.assertTrue(torch.equal(tokens, original_tokens))
        self.assertTrue(torch.equal(trajectory["visual"], original_trajectory["visual"]))
        raw = torch.cat(trace, 1)
        self.assertTrue(torch.equal(raw[..., :7], tokens[:, 3:, ..., :7]))
        self.assertTrue(torch.equal(raw[:, -1:], tokens[:, -1:]))
        self.assertFalse(torch.equal(raw[:, :1, ..., 7:], tokens[:, 3:4, ..., 7:]))

    def test_calibration_uses_all_features_and_normalized_real_moments(self):
        prediction = self.response(self.frames, self.history, self.actions)
        actual = {name: value.detach() + 1 for name, value in prediction.mean.items()}
        terms = physical_calibration_loss(prediction, actual, .5)
        self.assertAlmostEqual(terms["visual_mean"].item(), 1., places=6)
        self.assertAlmostEqual(terms["proprio_mean"].item(), 1., places=6)
        expected = nn.functional.mse_loss(prediction.moments["visual"], actual["visual"].square().mean(-1))
        self.assertTrue(torch.equal(terms["visual_moment"], expected))
        self.assertTrue(torch.equal(terms["total"], terms["visual_mean"] + terms["visual_moment"]
                                   + .5 * (terms["proprio_mean"] + terms["proprio_moment"])))

    def test_prepend_actual_event_has_same_endpoint_without_repeating_action(self):
        executed = torch.randn(1, 1, 2)
        source_actions, source_conditions = prepend_actual_event(
            executed, self.fact, self.actions, ((2, self.fact + 1),))
        self.assertEqual(source_actions.shape[1], self.actions.shape[1] + 1)
        self.assertTrue(torch.equal(source_actions[:, :1], executed))
        self.assertTrue(torch.equal(source_actions[:, 1:], self.actions))
        self.assertEqual([lag for lag, _ in source_conditions], [1, 3])
        source = self.response(self.frames, self.history, source_actions, source_conditions)
        destination = self.response(self.frames, self.history, self.actions, ((2, self.fact + 1),))
        self.assertEqual(source.future_tokens.shape[1], destination.future_tokens.shape[1] + 1)

    def test_parameter_roles_and_fail_fast_inputs(self):
        self.response.train()
        self.assertTrue(all(parameter.requires_grad for parameter in self.host.predictor.parameters()))
        self.assertFalse(any(parameter.requires_grad for parameter in self.host.encoder.parameters()))
        self.assertFalse(any(parameter.requires_grad for parameter in self.host.action_encoder.parameters()))
        self.assertFalse(any(parameter.requires_grad for parameter in self.host.proprio_encoder.parameters()))
        self.assertFalse(self.host.encoder.training)
        for conditions in (((4, self.fact),), ((0, self.fact),), ((1, self.fact[..., :2]),),
                           ((1, self.fact), (1, self.fact))):
            with self.assertRaises(ValueError):
                self.response(self.frames, self.history, self.actions, conditions)
        with self.assertRaises(ValueError):
            self.response(self.frames, self.history[:, :1], self.actions)


if __name__ == "__main__":
    unittest.main()
