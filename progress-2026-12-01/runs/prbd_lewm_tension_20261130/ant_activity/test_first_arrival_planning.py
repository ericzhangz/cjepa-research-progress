"""CPU-only deployment contracts; no checkpoint, environment, or GPU is used."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ant_host import AUTHOR
from learn_factual import FactualPilot, MATCHED_GOAL_ARMS
from learn_first_arrival import (IssuedPlanEvidence, matched_goal_first_arrival_loss,
                                 matched_observed_block_scores, matched_observed_interval_nll, public_episode)
from planning_consumer import (AntPlanningConsumer, AntPlanningWorldStepper,
                               make_world_model_policy)

for directory in (AUTHOR/'h_jepa', AUTHOR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


class TinyOriginalModel(nn.Module):
    level = 1

    def __init__(self):
        super().__init__()
        self.criterion_calls = 0

    def get_latent_action_queue(self):
        return None

    def criterion(self, info):
        self.criterion_calls += 1
        z = info['predicted_embed_0'][:, :, -int(info.get('cost_last_n', 1)):]
        return (z-info['goal_embed_0']).square().sum(-1).mean(-1)


class TinyHost(nn.Module):
    """Deterministic differentiable native-path double, not a learned model."""
    device = torch.device('cpu')

    def __init__(self):
        super().__init__()
        self.model = TinyOriginalModel()
        self.goal_visual_calls = 0
        self.proprio_reads = []
        self.predict_calls = 0

    @staticmethod
    def visual(rgb):
        value = torch.as_tensor(np.asarray(rgb).copy(), dtype=torch.float32).flatten(1).mean(-1)/255
        return value[:, None].expand(-1, 256)

    def encode_visual_goal(self, rgb):
        self.goal_visual_calls += 1
        return self.visual(rgb)

    def prepare_visual(self, rgb, proprio):
        if proprio is None:
            raise ValueError('No invented proprioception in the native double')
        body = torch.as_tensor(proprio, dtype=torch.float32)
        if body.shape != (len(rgb), 27):
            raise ValueError('Expected actual [B,27] body')
        self.proprio_reads.append(body.clone())
        return SimpleNamespace(base=torch.cat((self.visual(rgb), body.mean(-1, keepdim=True).expand(-1, 128)), -1))

    @staticmethod
    def pack_actions(actions):
        return torch.as_tensor(actions).reshape(len(actions), -1, 40)

    @staticmethod
    def action_embedding(packed):
        return packed.mean(-1, keepdim=True).expand(*packed.shape[:-1], 384)

    @staticmethod
    def read_visual(source, gain):
        delta = gain.flatten(1).mean(-1, keepdim=True)
        z = torch.cat((source.base[:, :256]+delta, source.base[:, 256:]), -1)
        return z, z[:, :192]

    def predict_hidden(self, history, packed, *, reference=False):
        self.predict_calls += 1
        z = history[:, -1]+packed.mean((1, 2))[:, None]*.2
        return z, z[:, :192]

    def predict(self, history, packed):
        return self.predict_hidden(history, packed)[0]


class TinyReceiver(nn.Module):
    def __init__(self, goal_dim):
        super().__init__()
        self.goal_dim = goal_dim
        self.prepare_calls = self.advance_calls = 0
        self.prepared_goals = []

    @staticmethod
    def initial(batch, device):
        return SimpleNamespace(value=torch.zeros(batch, 384, device=device))

    def prepare(self, state, window, action, goal, remaining):
        if goal.shape != (len(state.value), self.goal_dim):
            raise ValueError('Wrong preparation goal width')
        self.prepare_calls += 1
        self.prepared_goals.append(goal.clone())
        signal = state.value[:, :192]+goal.mean(-1, keepdim=True)+action[:, :192]+remaining
        return SimpleNamespace(gain=(.01*signal).reshape(-1, 3, 1, 64))

    def advance(self, state, prepared, z):
        self.advance_calls += 1
        return SimpleNamespace(value=.1*state.value+z)


class TinyArrivalHead(nn.Module):
    """Head interface double; future hazards remain action differentiable."""
    def __init__(self, root_logit=0.):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(.7))
        self.register_buffer('root_logit', torch.tensor(float(root_logit)))
        self.calls = []

    def forward(self, rollout, goal, remaining):
        b, s, n, d = rollout.shape
        if d != 384 or goal.shape != (b, 256) or remaining.shape != (b, 1):
            raise ValueError('First-arrival head contract mismatch')
        self.calls.append((rollout.detach().clone(), goal.detach().clone(), remaining.detach().clone()))
        future = self.scale*(rollout[:, :, 1:, 0]-goal[:, None, :1])
        root = self.root_logit.to(rollout).expand(b, s, 1)
        logits = torch.cat((root, future), -1)
        log_survival = F.logsigmoid(-logits).cumsum(-1)
        return SimpleNamespace(log_survival=log_survival, terminal_log_survival=log_survival[:, :, -1])


class TinyPilot(nn.Module):
    def __init__(self, *, arrival=True, root_logit=0.):
        super().__init__()
        self.host = TinyHost()
        self.receiver = TinyReceiver(256 if arrival else 384)
        self.scorer = nn.Sequential(nn.Linear(577, 1), nn.Sigmoid())
        if arrival:
            self.first_arrival_head = TinyArrivalHead(root_logit)


def rgb(value=32):
    return np.full((1, 2, 2, 3), value, dtype=np.uint8)


def initialized(arm='full', *, arrival=True, root_logit=0.):
    pilot = TinyPilot(arrival=arrival, root_logit=root_logit)
    consumer = AntPlanningConsumer(pilot, arm=arm,
        score_mode='first_arrival' if arrival else 'native_goal_cost')
    if arrival:
        consumer.reset_activity(rgb(), np.ones((1, 27)), rgb(96))
    else:
        consumer.reset_activity(rgb(), np.ones((1, 27)), rgb(96), np.full((1, 27), 2.))
    return consumer


class FirstArrivalPlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_visual_goal_only_reset_and_legacy_requires_actual_body(self):
        consumer = initialized()
        self.assertEqual(tuple(consumer.goal.shape), (1, 256))
        self.assertEqual(consumer.host.goal_visual_calls, 1)
        self.assertEqual(len(consumer.host.proprio_reads), 1)  # Current fact only.
        legacy = AntPlanningConsumer(TinyPilot(arrival=False))
        with self.assertRaisesRegex(ValueError, 'actual goal_raw_proprio'):
            legacy.reset_activity(rgb(), np.ones((1, 27)), rgb(96))
        legacy = initialized(arrival=False)
        self.assertEqual(tuple(legacy.goal.shape), (1, 384))
        self.assertEqual(len(legacy.host.proprio_reads), 2)

    def test_preparation_uses_visual_256_goal_and_late_replays_same_path(self):
        consumers = {arm: initialized(arm) for arm in ('full', 'no_prep', 'exact_late')}
        for j in range(1, 4):
            for consumer in consumers.values():
                consumer.observe_executed_block(np.full((1, 5, 8), .1*j), rgb(32+j),
                                                np.ones((1, 27)), raw_step=5*j)
        candidate = torch.zeros(1, 2, 3, 40, requires_grad=True)
        snapshots, costs = {}, {}
        for arm, consumer in consumers.items():
            snapshots[arm] = consumer.begin_query()
            before = consumer.pilot.receiver.prepare_calls, consumer.pilot.receiver.advance_calls
            costs[arm] = consumer.get_cost({}, candidate)
            self.assertEqual(before, (consumer.pilot.receiver.prepare_calls, consumer.pilot.receiver.advance_calls))
            self.assertTrue(all(goal.shape[-1] == 256 for goal in consumer.pilot.receiver.prepared_goals))
        torch.testing.assert_close(snapshots['full'].z, snapshots['exact_late'].z, atol=0, rtol=0)
        torch.testing.assert_close(costs['full'], costs['exact_late'], atol=0, rtol=0)
        self.assertEqual(snapshots['exact_late'].query_receptions, 3)
        self.assertEqual(consumers['no_prep'].pilot.receiver.prepare_calls, 0)

    def test_root_plus_every_prediction_and_terminal_survival_cost(self):
        consumer = initialized()
        snapshot = consumer.begin_query()
        for horizon in (1, 2, 7, 23, 70):
            actions = torch.full((1, 3, horizon, 40), .15, requires_grad=True)
            result = consumer.rollout({}, actions)
            cost = consumer.get_cost({}, actions)
            sequence, goals, remaining = consumer.pilot.first_arrival_head.calls[-1]
            self.assertEqual(tuple(sequence.shape), (1, 3, horizon+1, 384))
            torch.testing.assert_close(sequence[:, :, 0], snapshot.z[:, None].expand(-1, 3, -1))
            torch.testing.assert_close(goals, snapshot.goal)
            self.assertEqual(float(remaining[0, 0]), 1.)
            torch.testing.assert_close(cost, result['first_arrival_terminal_log_survival'].exp())
            self.assertTrue(bool(((cost >= 0) & (cost <= 1)).all()))
            self.assertEqual(consumer.host.model.criterion_calls, 0)

    def test_expected_failure_action_gradient_attenuates_with_root_completion(self):
        gradients = []
        for root_logit in (0., float(np.log(9.))):
            consumer = initialized(root_logit=root_logit)
            consumer.begin_query()
            actions = torch.full((1, 1, 2, 40), .1, requires_grad=True)
            gradient, = torch.autograd.grad(consumer.get_cost({}, actions).sum(), actions)
            gradients.append(gradient)
        self.assertGreater(float(gradients[0].norm()), 0.)
        # Unfinished root mass changes .5 -> .1. A log-cost would wrongly give 1.
        torch.testing.assert_close(gradients[1], .2*gradients[0], atol=1e-8, rtol=1e-5)

    def test_real_first_arrival_head_interface_and_action_gradient(self):
        from first_arrival import FirstArrivalHead
        pilot = TinyPilot()
        head = FirstArrivalHead()
        with torch.no_grad():
            head.linear.weight.zero_()
            head.linear.bias.zero_()
            head.linear.weight[0, 0] = .2
        pilot.first_arrival_head = head
        consumer = AntPlanningConsumer(pilot, score_mode='first_arrival')
        consumer.reset_activity(rgb(), np.ones((1, 27)), rgb(96))
        snapshot = consumer.begin_query()
        actions = torch.full((1, 2, 4, 40), .1, requires_grad=True)
        result = consumer.rollout({}, actions)
        distribution = head(result['predicted_embed_0'], snapshot.goal, torch.ones(1, 1))
        cost = consumer.get_cost({}, actions)
        torch.testing.assert_close(cost, distribution.terminal_survival)
        self.assertEqual(tuple(distribution.log_survival.shape), (1, 2, 5))
        gradient, = torch.autograd.grad(cost.sum(), actions)
        self.assertGreater(float(gradient.norm()), 0.)
        self.assertTrue(all(p.grad is None for p in head.parameters()))

    def test_legacy_cost_and_activity_horizon_contract_are_unchanged(self):
        legacy = initialized(arrival=False)
        legacy.begin_query()
        actions = torch.zeros(1, 2, 3, 40)
        expected = legacy.host.model.criterion(legacy.rollout({'cost_last_n': 2}, actions))
        torch.testing.assert_close(legacy.get_cost({'cost_last_n': 2}, actions), expected)
        self.assertEqual(legacy.snapshot.goal.shape[-1], 384)
        activity = AntPlanningConsumer(TinyPilot(arrival=False), score_mode='activity_probability')
        activity.reset_activity(rgb(), np.ones((1, 27)), rgb(96), np.ones((1, 27)))
        activity.begin_query()
        with self.assertRaisesRegex(ValueError, '23 native blocks'):
            activity.get_cost({}, torch.zeros(1, 1, 2, 40))
        result = activity.get_cost({}, torch.zeros(1, 1, 23, 40))
        self.assertTrue(bool(((result >= 0) & (result <= 1)).all()))

    def test_candidate_queries_do_not_commit_or_change_public_state(self):
        consumer = initialized()
        consumer.observe_executed_block(np.ones((1, 5, 8))*.1, rgb(33), np.ones((1, 27)), raw_step=5)
        consumer.begin_query()
        state, z = consumer.activity_state.value.clone(), consumer.current_z.clone()
        counts = consumer.public_version, consumer.pilot.receiver.prepare_calls, consumer.pilot.receiver.advance_calls
        actions = torch.ones(1, 2, 3, 40, requires_grad=True)
        consumer.get_cost({}, actions).sum().backward()
        consumer.get_cost({}, actions)
        self.assertEqual(counts, (consumer.public_version, consumer.pilot.receiver.prepare_calls,
                                  consumer.pilot.receiver.advance_calls))
        torch.testing.assert_close(state, consumer.activity_state.value, atol=0, rtol=0)
        torch.testing.assert_close(z, consumer.current_z, atol=0, rtol=0)
        self.assertGreater(float(actions.grad.norm()), 0.)
        self.assertTrue(all(p.grad is None for p in consumer.pilot.parameters()))

    def test_legal_short_horizon_and_deadline_are_explicit(self):
        consumer = initialized('no_prep')
        for j in range(1, 70):
            consumer.observe_executed_block(np.zeros((1, 5, 8)), rgb(32), np.ones((1, 27)), raw_step=j*5)
        consumer.begin_query()
        self.assertEqual(tuple(consumer.get_cost({}, torch.zeros(1, 1, 1, 40)).shape), (1, 1))
        with self.assertRaisesRegex(ValueError, 'deadline'):
            consumer.get_cost({}, torch.zeros(1, 1, 2, 40))

    def test_world_bridge_initializes_rgb_only_goal_and_legacy_fails_loudly(self):
        info = dict(pixels=rgb()[:, None], proprio=np.ones((1, 1, 27)), goal=rgb(96)[:, None])
        consumer = initialized()
        AntPlanningWorldStepper(consumer).reset_from_info(info)
        self.assertEqual(tuple(consumer.goal.shape), (1, 256))
        legacy = initialized(arrival=False)
        with self.assertRaisesRegex(ValueError, 'actual public goal_proprio'):
            AntPlanningWorldStepper(legacy).reset_from_info(info)

    def test_original_policy_and_gradient_solver_use_rgb_only_goal(self):
        import gymnasium as gym
        from stable_worldmodel.policy import PlanConfig
        from stable_worldmodel.solver import GradientSolver
        consumer = initialized()
        config = PlanConfig(horizon=2, receding_horizon=1, action_block=5)
        solver = GradientSolver(consumer, n_steps=1, min_its=0, num_samples=2,
            early_stop_patience=0, device='cpu', seed=0,
            optimizer_cls=torch.optim.SGD, optimizer_kwargs={'lr': .01})
        policy = make_world_model_policy(consumer, solver, config, process={}, transform={})
        policy.set_env(SimpleNamespace(num_envs=1,
            action_space=gym.spaces.Box(low=-1., high=1., shape=(1, 8), dtype=np.float32)))
        info = dict(pixels=rgb()[:, None], proprio=np.ones((1, 1, 27)), goal=rgb(96)[:, None],
                    goal_xy=np.ones((1, 2)), success=np.ones(1))
        actions = [policy.get_action(info) for _ in range(5)]
        self.assertEqual(len(solver.solve_records), 1)
        self.assertEqual(consumer.query_count, 1)
        self.assertEqual(consumer.public_version, 0)
        self.assertEqual(consumer.pilot.receiver.advance_calls, 0)
        self.assertTrue(all(a.shape == (1, 8) and np.isfinite(a).all() for a in actions))
        self.assertEqual(len(policy._action_buffer), 0)
        self.assertTrue(all(p.grad is None for p in consumer.pilot.parameters()))

    def test_missing_head_and_stale_snapshot_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'existing trained first_arrival_head'):
            AntPlanningConsumer(TinyPilot(arrival=False), score_mode='first_arrival')
        consumer = initialized()
        with self.assertRaisesRegex(RuntimeError, 'begin_query'):
            consumer.get_cost({}, torch.zeros(1, 1, 1, 40))
        consumer.begin_query()
        consumer.observe_executed_block(np.zeros((1, 5, 8)), rgb(), np.ones((1, 27)), raw_step=5)
        with self.assertRaisesRegex(RuntimeError, 'begin_query'):
            consumer.get_cost({}, torch.zeros(1, 1, 1, 40))


class DeclaredGoalTeachingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.host = TinyHost()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            self.pilot = FactualPilot(self.host, first_arrival=True, matched_readout=True)
        self.group = dict(pixels=np.full((4, 64, 64, 3), 10, np.uint8),
                          actions=np.zeros((3, 5, 8), np.float32),
                          proprio=np.ones((4, 27), np.float32),
                          goal_rgb=np.full((64, 64, 3), 29, np.uint8))

    def test_current_receipt_with_no_plan_or_future_record(self):
        reset = public_episode(self.host, self.group, through_root=0)
        self.assertEqual(tuple(reset["packed"].shape), (1, 0, 40))
        for loss in matched_goal_first_arrival_loss(self.pilot, reset, 0, success_prefix=[1]).values():
            self.assertEqual(loss.item(), 0.)  # reset alone never counts as an arrival
        prefix = public_episode(self.host, self.group, through_root=2)
        self.assertEqual(len(prefix["src"]), 3)
        self.assertEqual(len(self.host.proprio_reads), 4)  # reset plus only three frames
        with self.assertRaisesRegex(ValueError, "prefix"):
            public_episode(self.host, self.group, through_root=4)
        dense = np.zeros(11, dtype=int)
        hits = matched_goal_first_arrival_loss(self.pilot, prefix, 2, success_prefix=1-dense)
        misses = matched_goal_first_arrival_loss(self.pilot, prefix, 2, success_prefix=dense)
        self.assertEqual(self.host.predict_calls, 0)
        for arm in hits:
            torch.testing.assert_close(hits[arm].neg().exp()+misses[arm].neg().exp(), torch.ones((1, 1)))
        grad, = torch.autograd.grad(hits['goal_at_receipt'].sum(), self.pilot.receiver.prepare_map[-1].weight)
        self.assertTrue(grad.isfinite().all() and grad.abs().max() > 0)
        with self.assertRaisesRegex(ValueError, "through this root"):
            matched_goal_first_arrival_loss(self.pilot, prefix, 2, success_prefix=dense[:-1])

    def test_issued_prefix_has_the_same_loss_as_the_first_arrival_planner(self):
        prefix = public_episode(self.host, self.group, through_root=2)
        plan = np.full((1, 2, 40), .03, np.float32)
        solve = dict(before_raw_step=10, public_version=2, selected_normalized_actions=plan,
                     selected_raw_execution_actions=plan[:, :1].reshape(1, 5, 8))
        steps = [dict(raw_step=i, info_success=[[0]], executed_action=np.full((1, 8), .03, np.float32))
                 for i in range(1, 16)]
        evidence = IssuedPlanEvidence.from_log(solve, steps)
        losses = matched_goal_first_arrival_loss(self.pilot, prefix, 2, issued=evidence)
        self.assertEqual(self.host.predict_calls, 2)  # one followed block in each arm
        for arm, loss in losses.items():
            consumer = AntPlanningConsumer(self.pilot, arm=arm, score_mode='first_arrival')
            consumer.reset_activity(self.group['pixels'][:1], self.group['proprio'][:1], self.group['goal_rgb'][None])
            for step in (1, 2):
                consumer.observe_executed_block(self.group['actions'][step-1:step], self.group['pixels'][step:step+1],
                    self.group['proprio'][step:step+1], raw_step=5*step)
            consumer.begin_query()
            log_s = consumer.rollout({}, torch.from_numpy(plan[:, None]))['first_arrival_log_survival']
            torch.testing.assert_close(loss, -log_s[..., 1], atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "either"):
            matched_goal_first_arrival_loss(self.pilot, prefix, 2, issued=evidence, success_prefix=np.zeros(11))


class ObservedBlockTeachingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.host = TinyHost()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(21)
            self.pilot = FactualPilot(self.host, first_arrival=True, matched_readout=True)
        receiver = self.pilot.receiver
        goal_start = receiver.context_width-receiver.goal_width-1
        with torch.no_grad():
            for parameter in self.pilot.parameters():
                parameter.zero_()
            receiver.prepare_map[0].bias[0] = 1.
            receiver.prepare_map[0].weight[0, 0] = .5
            receiver.prepare_map[0].weight[0, goal_start] = .2
            receiver.prepare_map[-1].weight[:, 0] = .3
            receiver.advance_map[0].weight[0, -384] = 1.
            receiver.advance_map[-1].weight[0, 0] = .5
            self.pilot.first_arrival_head.linear.weight[0, 0] = .3
            self.pilot.first_arrival_head.linear.bias.fill_(-.7)
        self.body = np.ones((1, 27), dtype=np.float32)
        self.goal = self.host.encode_visual_goal(rgb(96))
        self.actions = torch.full((1, 4, 40), .03)
        # Four root observations, four actual blocks, deliberately no raw20 RGB.
        self.episode = dict(src=[self.host.prepare_visual(rgb(32+j), self.body) for j in range(4)],
                            packed=self.actions, goal=self.goal)

    def test_interval_counts_start_status_once_and_stops_after_first_hit(self):
        for start, hit in ((0, None), (0, 8), (1, 3), (1, 12), (1, None)):
            observed = np.zeros(21, dtype=int)
            if hit is not None:
                observed[hit] = 1
                observed[19] = 1  # A later re-entry never earns another event.
            risks = matched_observed_interval_nll(self.pilot, self.episode, observed,
                                                  start_root=start, end_root=4)
            for arm in MATCHED_GOAL_ARMS:
                consumer = AntPlanningConsumer(self.pilot, arm=arm, score_mode='first_arrival')
                consumer.reset_activity(rgb(32), self.body, rgb(96))
                log_terms = []
                for j in range(4):
                    if j:
                        consumer.observe_executed_block(self.actions[:, j-1].reshape(1, 5, 8),
                                                       rgb(32+j), self.body, raw_step=5*j)
                    if j < start:
                        continue
                    snapshot = consumer.begin_query()
                    rollout = consumer.rollout({}, self.actions[:, None, j:j+1])
                    law = self.pilot.first_arrival_head(rollout['predicted_embed_0'], snapshot.goal,
                                                       torch.tensor([[(70-j)/70]]))
                    if j == start and start > 0:
                        log_terms.append(law.log_probs[..., 0] if hit is not None and hit <= 5*j
                                         else law.log_survival[..., 0])
                    if hit is not None and hit <= 5*j:
                        break
                    category = 1 if hit is not None and hit <= 5*(j+1) else 2
                    log_terms.append(law.log_probs[..., category] - law.log_survival[..., 0])
                expected = -torch.stack(log_terms).sum()
                torch.testing.assert_close(risks[arm], expected, atol=1e-6, rtol=0)

    def test_interval_receipt_differences_reconstruct_shared_parameter_gradient(self):
        observed = np.zeros(21, dtype=int)
        observed[18] = 1
        early, late = MATCHED_GOAL_ARMS
        def difference(k=None):
            loss = matched_observed_interval_nll(self.pilot, self.episode, observed,
                                                 end_root=4, receipt_index=k)
            return loss[late]-loss[early]
        whole = difference()
        parts = sum(difference(k) for k in (1, 2, 3))
        torch.testing.assert_close(parts, whole, rtol=0, atol=1e-6)
        weights = (self.pilot.receiver.prepare_map[-1].weight, self.pilot.receiver.advance_map[-1].weight)
        for local, expected in zip(torch.autograd.grad(parts, weights), torch.autograd.grad(whole, weights)):
            self.assertTrue(expected.isfinite().all() and expected.abs().max() > 0)
            torch.testing.assert_close(local, expected, atol=1e-7, rtol=1e-5)
        for start, end in ((0, 0), (True, 2), (1, 71), (3, 2)):
            with self.assertRaisesRegex(ValueError, 'interval'):
                matched_observed_interval_nll(self.pilot, self.episode, observed, start_root=start, end_root=end)

    def test_root_and_block_sum_matches_each_deployed_three_class_probability(self):
        for first_hit in (None, 2, 8, 17):
            observed = np.zeros(21, dtype=int)
            if first_hit is not None:
                observed[first_hit] = 1
            scores = matched_observed_block_scores(self.pilot, self.episode, observed, roots=(0, 1, 2, 3))
            for arm in MATCHED_GOAL_ARMS:
                self.assertEqual(set(scores[arm]), {'root_nll', 'block_nll'})
                consumer = AntPlanningConsumer(self.pilot, arm=arm, score_mode='first_arrival')
                consumer.reset_activity(rgb(32), self.body, rgb(96))
                for j in range(4):
                    if j:
                        consumer.observe_executed_block(self.actions[:, j-1].reshape(1, 5, 8),
                            rgb(32+j), self.body, raw_step=5*j)
                    snapshot = consumer.begin_query()
                    output = consumer.rollout({}, self.actions[:, None, j:j+1])
                    remaining = torch.full((1, 1), (350-5*j)/350)
                    law = self.pilot.first_arrival_head(output['predicted_embed_0'], snapshot.goal, remaining)
                    already = first_hit is not None and first_hit <= 5*j
                    arrives = first_hit is not None and 5*j < first_hit <= 5*(j+1)
                    category = 0 if already else (1 if arrives else 2)
                    total = scores[arm]['root_nll'][j]+scores[arm]['block_nll'][j]
                    # softplus hazard scoring and log-sigmoid categories can
                    # differ by one float32 rounding unit before their sum.
                    torch.testing.assert_close(total, -law.log_probs[0, 0, category],
                                               rtol=0, atol=2*torch.finfo(total.dtype).eps)
                    if already:
                        self.assertEqual(scores[arm]['block_nll'][j].item(), 0.)
            self.assertEqual(scores['goal_at_receipt']['root_nll'][0].item(), 0.)

    def test_default_full_clock_needs_no_image_after_the_last_scored_block(self):
        ep = dict(self.episode, src=self.episode['src'][:1]*70,
                  packed=self.actions[:, :1].expand(1, 70, 40))
        observed = np.zeros(351, dtype=int)
        observed[0] = 1  # Reset occupancy is not an activity success.
        observed[77] = 1
        scores = matched_observed_block_scores(self.pilot, ep, observed)
        for arm in MATCHED_GOAL_ARMS:
            for value in scores[arm].values():
                self.assertEqual(tuple(value.shape), (70,))
                self.assertTrue(value.isfinite().all())
            self.assertEqual(scores[arm]['root_nll'][0].item(), 0.)
            self.assertTrue((scores[arm]['block_nll'][:16] > 0).all())
            torch.testing.assert_close(scores[arm]['block_nll'][16:], torch.zeros(54), atol=0, rtol=0)

    def test_sparse_roots_commit_each_real_arrival_once_and_ignore_unseen_tails(self):
        from unittest.mock import patch
        class Sources(list):
            def __getitem__(self, index):
                self.accesses.append(index)
                return super().__getitem__(index)
        sources = Sources(self.episode['src'])
        sources.accesses = []
        ep = dict(self.episode, src=sources)
        observed = np.zeros(21, dtype=int)
        with patch.object(self.pilot, 'commit', wraps=self.pilot.commit) as commits:
            sparse = matched_observed_block_scores(self.pilot, ep, observed, roots=(0, 3))
        self.assertEqual([call.args[2] for call in commits.call_args_list], [1, 1, 2, 2, 3, 3])
        self.assertEqual([call.kwargs['arm'] for call in commits.call_args_list], list(MATCHED_GOAL_ARMS)*3)
        self.assertEqual(max(sources.accesses), 3)
        self.assertEqual(self.host.predict_calls, 4)  # One real block per scored root/arm.
        dense = matched_observed_block_scores(self.pilot, self.episode, observed, roots=(0, 1, 2, 3))
        for arm in MATCHED_GOAL_ARMS:
            for kind in sparse[arm]:
                torch.testing.assert_close(sparse[arm][kind], dense[arm][kind][[0, 3]], atol=0, rtol=0)
        # Only inputs through the last scored block are relevant, even if a
        # complete activity record has additional unconsumed values.
        longer = dict(ep, packed=torch.cat((self.actions, torch.full((1, 2, 40), torch.nan)), dim=1))
        success_tail = np.r_[observed, np.full(330, np.nan)]
        extra = matched_observed_block_scores(self.pilot, longer, success_tail, roots=(0, 3))
        for arm in MATCHED_GOAL_ARMS:
            for kind in sparse[arm]:
                torch.testing.assert_close(extra[arm][kind], sparse[arm][kind], atol=0, rtol=0)

    def test_root_status_ignores_next_actions_and_future_hit_labels(self):
        missed = np.zeros(21, dtype=int)
        hit_next = missed.copy()
        hit_next[13] = 1
        already = missed.copy()
        already[7] = 1
        misses = matched_observed_block_scores(self.pilot, self.episode, missed, roots=(2,))
        hits = matched_observed_block_scores(self.pilot, self.episode, hit_next, roots=(2,))
        past = matched_observed_block_scores(self.pilot, self.episode, already, roots=(2,))
        changed = self.actions.clone()
        changed[:, 2] += 2.
        other = matched_observed_block_scores(self.pilot, dict(self.episode, packed=changed), missed, roots=(2,))
        for arm in MATCHED_GOAL_ARMS:
            torch.testing.assert_close(misses[arm]['root_nll'], hits[arm]['root_nll'], atol=0, rtol=0)
            torch.testing.assert_close(misses[arm]['root_nll'], other[arm]['root_nll'], atol=0, rtol=0)
            self.assertFalse(torch.equal(misses[arm]['block_nll'], other[arm]['block_nll']))
            torch.testing.assert_close(past[arm]['root_nll'].neg().exp()+misses[arm]['root_nll'].neg().exp(),
                                       torch.ones(1))
            torch.testing.assert_close(hits[arm]['block_nll'].neg().exp()+misses[arm]['block_nll'].neg().exp(),
                                       torch.ones(1))
            self.assertEqual(past[arm]['block_nll'].item(), 0.)

    def test_later_nonterminal_block_loss_reaches_earlier_native_gain(self):
        from unittest.mock import patch
        with patch.object(self.host, 'read_visual', wraps=self.host.read_visual) as reads:
            scores = matched_observed_block_scores(self.pilot, self.episode, np.zeros(21), roots=(0, 1, 2, 3))
        first_gain = reads.call_args_list[0].args[1]
        self.assertEqual(torch.count_nonzero(self.pilot.history_readout.weight).item(), 0)
        grad, = torch.autograd.grad(scores['goal_at_receipt']['block_nll'][2], first_gain)
        self.assertTrue(grad.isfinite().all() and grad.abs().max() > 0)

    def test_invalid_roots_and_incomplete_dense_observations_fail(self):
        for roots in ((), (1, 1), (2, 1), (-1,), (70,), (True,), (np.int64(1),)):
            with self.subTest(roots=roots), self.assertRaises(ValueError):
                matched_observed_block_scores(self.pilot, self.episode, np.zeros(21), roots=roots)
        for observed in (np.zeros(15), np.zeros((1, 16)), np.r_[np.zeros(15), .2]):
            with self.assertRaises(ValueError):
                matched_observed_block_scores(self.pilot, self.episode, observed, roots=(2,))
        with self.assertRaisesRegex(ValueError, 'control blocks'):
            matched_observed_block_scores(self.pilot, dict(self.episode, packed=self.actions[:, :2]),
                                          np.zeros(16), roots=(2,))


if __name__ == '__main__':
    unittest.main()
