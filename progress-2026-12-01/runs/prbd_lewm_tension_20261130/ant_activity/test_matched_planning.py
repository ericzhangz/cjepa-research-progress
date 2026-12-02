"""Matched deployment contracts with tiny doubles, no model/env/checkpoint."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from learn_factual import (FactualPilot, HORIZON, MATCHED_ARMS, MATCHED_GOAL_ARMS,
                           MATCHED_HISTORY_ARMS)
from learn_first_arrival import (IssuedPlanEvidence, paired_issued_plan_loss,
                                 paired_plan_distributions, paired_receipt_failure,
                                 matched_observed_block_scores)
from first_arrival import first_arrival_distribution
from planning_consumer import AntPlanningConsumer, AntPlanningWorldStepper
from tension import ActivityPreparation, ActivityState


class TinyModel(nn.Module):
    level = 1

    def get_latent_action_queue(self): return None

    def criterion(self, info):
        return (info['predicted_embed_0'][:, :, 1:]-info['goal_embed_0']).square().sum((-1, -2))


class TinyHost(nn.Module):
    device = torch.device('cpu')

    def __init__(self, events):
        super().__init__()
        self.events = events
        self.model = TinyModel()

    def prepare_visual(self, rgb, proprio):
        self.events.append('encode')
        value = torch.as_tensor(rgb, dtype=torch.float32).flatten(1).mean(-1)
        return SimpleNamespace(base=value[:, None].expand(-1, 384).clone())

    def encode_visual_goal(self, rgb):
        self.events.append('goal')
        value = torch.as_tensor(rgb, dtype=torch.float32).flatten(1).mean(-1)
        return value[:, None].expand(-1, 256)

    def pack_actions(self, actions):
        self.events.append('pack')
        return actions.reshape(len(actions), 1, 40)

    @staticmethod
    def action_embedding(packed):
        return packed.mean(-1, keepdim=True).expand(-1, -1, 384)

    def read_visual(self, source, gain):
        self.events.append('read')
        z = source.base+gain.flatten(1).mean(-1, keepdim=True)
        return z, z[:, :192]

    def predict_hidden(self, history, packed, *, reference=False):
        self.events.append('predict')
        z = history[:, -1]+packed.mean((1, 2))[:, None]
        return z, z[:, :192]

    def predict(self, history, packed):
        return self.predict_hidden(history, packed)[0]


class TinyReceiver(nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def initial(self, batch, device):
        self.events.append('initial')
        return ActivityState(torch.zeros(batch, 192, device=device))

    def prepare(self, state, window, action, goal, remaining):
        self.events.append('legacy_prepare')
        context = torch.cat((state.value, window.flatten(1)), -1)
        return ActivityPreparation(torch.ones(len(goal), 3, 1, 64), context)

    def advance(self, state, prepared, z):
        self.events.append('advance')
        return ActivityState(state.value+z[:, :192])


class TinyPilot(nn.Module):
    def __init__(self, enabled=True):
        super().__init__()
        self.events = []
        self.host = TinyHost(self.events)
        self.receiver = TinyReceiver(self.events)
        self.history_readout = nn.Linear(192, 384, bias=False) if enabled else None
        if enabled:
            with torch.no_grad(): self.history_readout.weight.fill_(1/192)
        self.prepared = []
        self.query_prestates = []

    def prepare_matched(self, state, last_raw_window, packed, goal, remaining, arm):
        self.events.append('matched_prepare')
        self.prepared.append((state, last_raw_window.clone(), packed.clone(), goal.clone(), remaining.clone(), arm))
        context = torch.cat((state.value, last_raw_window.flatten(1)), -1)
        gain = torch.full((len(goal), 3, 1, 64), 2. if arm=='matched_early' else 3.)
        return ActivityPreparation(gain, context)

    def matched_query_root(self, z, prestate):
        self.events.append('history_query')
        if not isinstance(prestate, ActivityState): raise TypeError('Expected pre-receipt ActivityState')
        self.query_prestates.append(prestate)
        return z+self.history_readout(prestate.value)

    def receive_matched(self, *args, **kwargs):
        raise AssertionError('The one-stage receive would encode before Prepare')


def rgb(value): return np.full((1, 2, 2, 3), value, dtype=np.uint8)


def initialized(arm):
    pilot = TinyPilot()
    consumer = AntPlanningConsumer(pilot, arm=arm)
    consumer.reset_activity(rgb(1), np.ones((1, 27)), rgb(7), np.ones((1, 27)))
    return consumer


class MatchedPlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_explicit_enablement_and_default_legacy_contract(self):
        for arm in MATCHED_ARMS:
            with self.assertRaisesRegex(ValueError, 'history_readout'):
                AntPlanningConsumer(TinyPilot(enabled=False), arm=arm)
            disabled = TinyPilot()
            del disabled.history_readout
            with self.assertRaisesRegex(ValueError, 'history_readout'):
                AntPlanningConsumer(disabled, arm=arm)
        default = AntPlanningConsumer(TinyPilot(enabled=False))
        self.assertEqual(default.arm, 'full')
        self.assertEqual(default.score_mode, 'native_goal_cost')

    def test_raw0_uses_objective_base_and_initial_state(self):
        snapshots = []
        for arm in MATCHED_ARMS:
            c = initialized(arm)
            self.assertIs(c.current_prestate, c.activity_state)
            self.assertIsInstance(c.current_prestate, ActivityState)
            snap = c.begin_query()
            torch.testing.assert_close(snap.z, c.current_source.base, atol=0, rtol=0)
            self.assertEqual(c.pilot.query_prestates, [])
            self.assertEqual(c.arrival_receptions, 0)
            self.assertEqual(snap.query_receptions, 0)
            snapshots.append(snap.z)
        for snapshot in snapshots[1:]:
            torch.testing.assert_close(snapshot, snapshots[0], atol=0, rtol=0)

    def test_prepare_before_current_encoding_and_prestate_reference(self):
        for arm in MATCHED_ARMS:
            c = initialized(arm)
            old_state = c.activity_state
            c.pilot.events.clear()
            z = c.observe_executed_block(np.full((1, 5, 8), .2), rgb(5), np.ones((1, 27)), raw_step=5)
            self.assertEqual(c.pilot.events, ['pack', 'matched_prepare', 'encode', 'read', 'advance'])
            self.assertIs(c.current_prestate, old_state)
            self.assertIsNot(c.activity_state, old_state)
            torch.testing.assert_close(old_state.value, torch.zeros(1, 192), atol=0, rtol=0)
            state, window, packed, goal, remaining, recorded_arm = c.pilot.prepared[-1]
            self.assertIs(state, old_state)
            torch.testing.assert_close(window, torch.ones(1, 1, 384))
            self.assertEqual(tuple(packed.shape), (1, 1, 40))
            self.assertEqual(recorded_arm, arm)
            torch.testing.assert_close(remaining, torch.full((1, 1), 345/350))
            self.assertIs(c.current_z, z)
            self.assertEqual(c.arrival_receptions, 1)
            self.assertEqual(c.public_version, 1)

    def test_each_query_builds_one_shared_root_and_candidates_never_commit(self):
        for arm in MATCHED_ARMS:
            c = initialized(arm)
            for step, value in ((5, 5), (10, 9)):
                c.observe_executed_block(np.zeros((1, 5, 8)), rgb(value), np.ones((1, 27)), raw_step=step)
            current = c.current_z.clone()
            state = c.activity_state
            prestate = c.current_prestate
            received_before = c.arrival_receptions
            snapshot = c.begin_query()
            self.assertIs(c.pilot.query_prestates[-1], prestate)
            torch.testing.assert_close(snapshot.z, current+c.pilot.history_readout(prestate.value))
            calls = len(c.pilot.query_prestates)
            actions = torch.ones(1, 3, 2, 40, requires_grad=True)
            output = c.rollout({}, actions)
            costs = c.get_cost({}, actions)
            grad, = torch.autograd.grad(costs.sum(), actions)
            self.assertGreater(float(grad.norm()), 0)
            self.assertEqual(len(c.pilot.query_prestates), calls)
            torch.testing.assert_close(output['predicted_embed_0'][:, :, 0], snapshot.z[:, None].expand(-1, 3, -1))
            self.assertIs(c.activity_state, state)
            self.assertIs(c.current_prestate, prestate)
            torch.testing.assert_close(c.current_z, current, atol=0, rtol=0)
            repeat = c.begin_query()
            torch.testing.assert_close(repeat.z, snapshot.z, atol=0, rtol=0)
            self.assertEqual(len(c.pilot.query_prestates), calls+1)
            self.assertEqual(c.arrival_receptions, received_before)
            self.assertEqual(c.query_receptions, 0)
            self.assertEqual(c.work_and_storage()['retained_distinct_source_objects'], 1)

    def test_next_prepare_uses_independent_raw_window_and_new_prestate(self):
        c = initialized('matched_early')
        c.observe_executed_block(np.zeros((1, 5, 8)), rgb(5), np.ones((1, 27)), raw_step=5)
        formed = c.current_z.clone()
        state = c.activity_state
        c.begin_query()
        c.observe_executed_block(np.zeros((1, 5, 8)), rgb(9), np.ones((1, 27)), raw_step=10)
        self.assertIs(c.pilot.prepared[-1][0], state)
        self.assertIs(c.current_prestate, state)
        torch.testing.assert_close(c.pilot.prepared[-1][1], torch.full((1, 1, 384), 5.))
        self.assertFalse(torch.equal(c.pilot.prepared[-1][1][:, 0], formed))
        self.assertIsNone(c.snapshot)
        with self.assertRaisesRegex(RuntimeError, 'begin_query'):
            c.get_cost({}, torch.zeros(1, 1, 1, 40))
        before = c.public_version
        with self.assertRaisesRegex(ValueError, 'exactly five'):
            c.observe_executed_block(np.zeros((1, 5, 8)), rgb(9), np.ones((1, 27)), raw_step=10)
        self.assertEqual(c.public_version, before)

    def test_old_three_arms_keep_their_call_program(self):
        for arm in ('full', 'no_prep', 'exact_late'):
            c = initialized(arm)
            c.pilot.events.clear()
            c.observe_executed_block(np.zeros((1, 5, 8)), rgb(5), np.ones((1, 27)), raw_step=5)
            expected = ['pack', 'legacy_prepare', 'encode', 'read', 'advance'] if arm=='full' else ['pack', 'encode']
            self.assertEqual(c.pilot.events, expected)
            c.pilot.events.clear()
            c.begin_query()
            self.assertEqual(c.pilot.events, ['initial', 'legacy_prepare', 'read', 'advance'] if arm=='exact_late' else [])
            self.assertEqual(c.arrival_receptions, int(arm=='full'))
            self.assertEqual(c.query_receptions, int(arm=='exact_late'))

    def test_stepper_prepares_only_after_five_acknowledged_controls(self):
        c = initialized('matched_late')
        bridge = AntPlanningWorldStepper(c)
        info = dict(pixels=rgb(1)[:, None], proprio=np.ones((1, 1, 27)),
                    goal=rgb(7)[:, None], goal_proprio=np.ones((1, 1, 27)))
        bridge.reset_from_info(info)
        events = c.pilot.events
        events.clear()
        class Policy:
            def get_action(self, info):
                events.append('plan_action')
                return np.zeros((1, 8), dtype=np.float32)
        class Replies:
            count = 0
            def __init__(self): self.unwrapped = self
            def step(self, actions):
                events.append('environment_return')
                self.count += 1
                reply = dict(pixels=rgb(5)[:, None], proprio=np.ones((1, 1, 27))) if self.count==5 else {}
                return None, np.zeros(1), np.zeros(1, bool), np.zeros(1, bool), reply
        world = SimpleNamespace(policy=Policy(), envs=Replies(), infos=info)
        for _ in range(4): bridge.step(world)
        self.assertEqual(c.public_version, 0)
        self.assertNotIn('matched_prepare', events)
        bridge.step(world)
        self.assertEqual(events[-7:], ['plan_action', 'environment_return', 'pack', 'matched_prepare', 'encode', 'read', 'advance'])
        self.assertEqual(c.public_version, 1)
        self.assertEqual(bridge.completed_steps, 5)


class MatchedActivityScoreTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            self.pilot = FactualPilot(TinyHost([]), matched_readout=True)
        self.body = np.ones((1, 27), dtype=np.float32)
        self.goal = self.pilot.host.prepare_visual(rgb(4), self.body).base
        self.actions = torch.full((1, HORIZON + 2, 40), .01)
        self.episode = dict(src=[self.pilot.host.prepare_visual(rgb(i), self.body) for i in (1, 2, 3)],
                            packed=self.actions, y=torch.tensor([1.]))

    def test_raw_zero_and_gradient_from_the_same_factual_outcome(self):
        pilot = self.pilot
        self.assertEqual(torch.count_nonzero(pilot.history_readout.weight).item(), 0)
        at_reset = pilot.matched_activity_risk(self.episode, 0, self.goal)
        torch.testing.assert_close(at_reset['matched_early'], at_reset['matched_late'], rtol=0, atol=0)
        risks = pilot.matched_activity_risk(self.episode, 2, self.goal)
        loss = torch.stack(list(risks.values())).mean()
        grads = torch.autograd.grad(loss, [pilot.history_readout.weight, pilot.receiver.prepare_map[-1].weight])
        self.assertTrue(all(g.isfinite().all() and g.abs().max() > 0 for g in grads))
        self.assertIsNone(FactualPilot(TinyHost([])).history_readout)

    def test_factual_risk_matches_the_score_actually_read_by_planning(self):
        # Exercise both nonzero reading paths using fixed software fixtures.
        with torch.no_grad():
            self.pilot.receiver.prepare_map[-1].weight.fill_(.001)
            self.pilot.history_readout.weight.fill_(.002)
        by_arm = self.pilot.matched_activity_risk(self.episode, 2, self.goal)
        for arm, risk in by_arm.items():
            consumer = AntPlanningConsumer(self.pilot, arm=arm, score_mode='activity_probability')
            consumer.reset_activity(rgb(1), self.body, rgb(4), self.body)
            for step in (1, 2):
                block = self.actions[:, step-1].reshape(1, 5, 8)
                consumer.observe_executed_block(block, rgb(step+1), self.body, raw_step=5*step)
            consumer.begin_query()
            cost = consumer.get_cost({}, self.actions[:, None, 2:])
            torch.testing.assert_close((1-cost[:, 0]-self.episode['y']).square(), risk)


class GoalMatchedActivityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.host = TinyHost([])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8)
            self.pilot = FactualPilot(self.host, matched_readout=True)
        receiver = self.pilot.receiver
        self.goal_start = receiver.context_width-receiver.goal_width-1
        # Make each legal route and the forbidden direct goal bypass observable.
        with torch.no_grad():
            for parameter in self.pilot.parameters():
                parameter.zero_()
            receiver.prepare_map[0].bias[0] = .1
            receiver.prepare_map[0].weight[0, 0] = .5
            receiver.prepare_map[0].weight[0, self.goal_start] = .2
            receiver.prepare_map[-1].weight[:, 0] = .3
            receiver.advance_map[0].weight[0, 0] = .3
            receiver.advance_map[0].weight[0, self.goal_start] = 4.
            receiver.advance_map[0].weight[0, -384] = .2
            receiver.advance_map[-1].weight[0, 0] = .4
            self.pilot.history_readout.weight[:, 0] = .1
            self.pilot.scorer[0].weight[0, 0] = .2
            self.pilot.scorer[0].weight[0, 192] = .1
            self.pilot.scorer[2].weight[0, 0] = .2
        self.body = np.ones((1, 27), dtype=np.float32)
        self.goals = [self.host.prepare_visual(rgb(value), self.body).base for value in (4, 7)]
        self.actions = torch.full((1, HORIZON+4, 40), .01)
        self.episode = dict(src=[self.host.prepare_visual(rgb(j), self.body) for j in range(1, 6)],
                            packed=self.actions, y=torch.tensor([1.]))

    def test_both_goal_arms_keep_old_state_in_gain_and_block_direct_advance_goal(self):
        receiver = self.pilot.receiver
        old = ActivityState(torch.full((1, 192), .3))
        last = self.episode['src'][0].base[:, None]
        block = self.actions[:, :1]
        remaining = torch.full((1, 1), .9)
        same_z = self.episode['src'][1].base
        for arm in MATCHED_GOAL_ARMS:
            a, b = [self.pilot.prepare_matched(old, last, block, goal, remaining, arm) for goal in self.goals]
            torch.testing.assert_close(a.context, b.context, atol=0, rtol=0)
            torch.testing.assert_close(a.context[:, :192], old.value, atol=0, rtol=0)
            self.assertEqual(torch.count_nonzero(a.context[:, self.goal_start:-1]).item(), 0)
            torch.testing.assert_close(receiver.advance(old, a, same_z).value,
                                       receiver.advance(old, b, same_z).value, atol=0, rtol=0)
            changed = self.pilot.prepare_matched(ActivityState(old.value+.2), last, block,
                                                 self.goals[0], remaining, arm)
            self.assertFalse(torch.equal(a.gain, changed.gain))
            self.assertEqual(torch.equal(a.gain, b.gain), arm == 'goal_at_query')
        # The fixture would detect accidentally retaining the legacy bypass.
        action = self.host.action_embedding(block)[:, 0]
        a, b = [receiver.prepare(old, last, action, goal, remaining) for goal in self.goals]
        self.assertFalse(torch.equal(receiver.advance(old, a, same_z).value,
                                     receiver.advance(old, b, same_z).value))

    def test_query_goal_cannot_enter_shared_receipts_from_reset_across_roots(self):
        consumers = {}
        for arm in MATCHED_GOAL_ARMS:
            consumers[arm] = [AntPlanningConsumer(self.pilot, arm=arm, score_mode='activity_probability')
                              for _ in self.goals]
            for consumer, value in zip(consumers[arm], (4, 7)):
                consumer.reset_activity(rgb(1), self.body, rgb(value), self.body)
        prefix = dict(src=self.episode['src'], packed=self.actions[:, :4])
        for root in range(5):
            for arm in MATCHED_GOAL_ARMS:
                a, b = consumers[arm]
                if root:
                    for consumer in (a, b):
                        consumer.observe_executed_block(self.actions[:, root-1].reshape(1, 5, 8),
                            rgb(root+1), self.body, raw_step=5*root)
                same = arm == 'goal_at_query' or root == 0
                self.assertEqual(torch.equal(a.current_z, b.current_z), same)
                self.assertEqual(torch.equal(a.activity_state.value, b.activity_state.value), same)
                for consumer, goal in zip((a, b), self.goals):
                    snapshot = consumer.begin_query()
                    torch.testing.assert_close(snapshot.goal, goal, atol=0, rtol=0)
                    roots = self.pilot.matched_factual_roots(prefix, root, goal, comparison='goal')
                    torch.testing.assert_close(snapshot.z, roots[arm], atol=0, rtol=0)
            if root:
                a, b = consumers['goal_at_query']
                actions = self.actions[:, None, root:root+HORIZON]
                self.assertFalse(torch.equal(a.get_cost({}, actions), b.get_cost({}, actions)))

    def test_actual_planning_cost_equals_goal_risk_and_uses_equal_call_budgets(self):
        from unittest.mock import patch
        goal = self.goals[0]
        self.host.events.clear()
        risks = self.pilot.matched_activity_risk(self.episode, 2, goal, comparison='goal')
        self.assertEqual(tuple(risks), MATCHED_GOAL_ARMS)
        self.assertEqual(self.host.events.count('read'), 4)
        self.assertEqual(self.host.events.count('predict'), 2*HORIZON)
        self.assertFalse(torch.equal(*risks.values()))
        budgets = []
        for arm, risk in risks.items():
            consumer = AntPlanningConsumer(self.pilot, arm=arm, score_mode='activity_probability')
            consumer.reset_activity(rgb(1), self.body, rgb(4), self.body)
            for root in (1, 2):
                consumer.observe_executed_block(self.actions[:, root-1].reshape(1, 5, 8),
                    rgb(root+1), self.body, raw_step=5*root)
            state, received = consumer.activity_state, consumer.current_z.clone()
            self.host.events.clear()
            with patch.object(self.pilot, 'matched_query_root', wraps=self.pilot.matched_query_root) as query:
                consumer.begin_query()
                info = {}
                cost = consumer.get_cost(info, self.actions[:, None, 2:2+HORIZON])
                self.assertEqual(query.call_count, 1)
            torch.testing.assert_close((1-cost[:, 0]-self.episode['y']).square(), risk, atol=0, rtol=0)
            torch.testing.assert_close(info['goal_embed_0'], goal[:, None, None], atol=0, rtol=0)
            self.assertIs(consumer.activity_state, state)
            torch.testing.assert_close(consumer.current_z, received, atol=0, rtol=0)
            self.assertEqual(self.host.events.count('read'), 0)
            self.assertEqual(self.host.events.count('predict'), HORIZON)
            budget = consumer.work_and_storage()
            budgets.append({key:value for key, value in budget.items() if key != 'arm'})
            self.assertEqual(budget['arrival_receptions'], 2)
            self.assertEqual(budget['query_receptions'], 0)
        self.assertEqual(*budgets)

    def test_goal_switches_are_explicit_bool_and_invalid_comparisons_fail(self):
        receiver = self.pilot.receiver
        args = (receiver.initial(1), self.episode['src'][0].base[:, None],
                self.host.action_embedding(self.actions[:, :1])[:, 0], self.goals[0], torch.ones(1, 1))
        for name in ('condition_gain_on_state', 'condition_gain_on_goal', 'condition_advance_on_goal'):
            with self.assertRaisesRegex(TypeError, name):
                receiver.prepare(*args, **{name:1})
        with self.assertRaisesRegex(ValueError, 'comparison'):
            self.pilot.matched_activity_risk(self.episode, 2, self.goals[0], comparison='unknown')


class SingleReceiptMatchedTests(unittest.TestCase):
    def setUp(self):
        GoalMatchedActivityTests.setUp(self)

    def test_shared_late_prefix_forks_once_then_continues_both_early(self):
        from unittest.mock import patch
        for comparison, arms in (('history', MATCHED_HISTORY_ARMS), ('goal', MATCHED_GOAL_ARMS)):
            calls = []
            commit = self.pilot.commit
            def record(state, episode, j, goals, *, arm=None):
                result = commit(state, episode, j, goals, arm=arm)
                calls.append((j, arm, state, result[0]))
                return result
            with patch.object(self.pilot, 'commit', side_effect=record):
                rows = dict(self.pilot.iter_matched_factual_roots(
                    self.episode, (0, 1, 2, 3, 4), self.goals[0],
                    comparison=comparison, receipt_index=3))
            early, late = arms
            self.assertEqual([(j, arm) for j, arm, *_ in calls],
                             [(1, late), (2, late), (3, early), (3, late), (4, early), (4, early)])
            self.assertIs(calls[2][2], calls[1][3])
            self.assertIs(calls[3][2], calls[1][3])
            self.assertIs(calls[4][2], calls[2][3])
            self.assertIs(calls[5][2], calls[3][3])
            self.assertIsNot(calls[4][2], calls[5][2])
            for root in (0, 1, 2):
                torch.testing.assert_close(rows[root][early], rows[root][late], atol=0, rtol=0)
            for root in (3, 4):
                self.assertFalse(torch.equal(rows[root][early], rows[root][late]))

    def test_sparse_queries_do_not_read_labels_or_unseen_facts_and_wrappers_agree(self):
        class Sources(list):
            def __getitem__(self, index):
                if not isinstance(index, int) or not 0 <= index <= 4:
                    raise AssertionError('Read beyond the last actual query root')
                return super().__getitem__(index)
        class PublicPrefix(dict):
            def __getitem__(self, key):
                if key == 'y':
                    raise AssertionError('A factual root must not read its outcome')
                return super().__getitem__(key)
        packed = self.actions.clone()
        packed[:, 4:] = torch.nan
        prefix = PublicPrefix(src=Sources(self.episode['src']+[object()]), packed=packed)
        for comparison, arms in (('history', MATCHED_HISTORY_ARMS), ('goal', MATCHED_GOAL_ARMS)):
            rows = dict(self.pilot.iter_matched_factual_roots(
                prefix, (0, 1, 4), self.goals[0], comparison=comparison, receipt_index=3))
            wrapped = self.pilot.matched_factual_roots(
                prefix, 4, self.goals[0], comparison=comparison, receipt_index=3)
            risks = self.pilot.matched_activity_risk(
                self.episode, 4, self.goals[0], comparison=comparison, receipt_index=3)
            for arm in arms:
                torch.testing.assert_close(wrapped[arm], rows[4][arm], atol=0, rtol=0)
                _, probability = self.pilot.forecast(self.episode, 4, rows[4][arm], self.goals[0])
                torch.testing.assert_close(risks[arm], (probability-self.episode['y']).square(), atol=0, rtol=0)

    def test_none_keeps_old_behavior_and_single_receipt_has_both_standard_endpoints(self):
        for comparison, arms in (('history', MATCHED_HISTORY_ARMS), ('goal', MATCHED_GOAL_ARMS)):
            early, late = arms
            old = self.pilot.matched_factual_roots(self.episode, 4, self.goals[0], comparison=comparison)
            explicit = self.pilot.matched_factual_roots(
                self.episode, 4, self.goals[0], comparison=comparison, receipt_index=None)
            first = self.pilot.matched_factual_roots(
                self.episode, 4, self.goals[0], comparison=comparison, receipt_index=1)
            last = self.pilot.matched_factual_roots(
                self.episode, 4, self.goals[0], comparison=comparison, receipt_index=4)
            for arm in arms:
                torch.testing.assert_close(explicit[arm], old[arm], atol=0, rtol=0)
            torch.testing.assert_close(first[early], old[early], atol=0, rtol=0)
            torch.testing.assert_close(last[late], old[late], atol=0, rtol=0)

    def test_native_planning_single_receipt_matches_offline_without_candidate_commits(self):
        from unittest.mock import patch
        for comparison, arms in (('history', MATCHED_HISTORY_ARMS), ('goal', MATCHED_GOAL_ARMS)):
            offline = dict(self.pilot.iter_matched_factual_roots(
                self.episode, (0, 1, 2, 3, 4), self.goals[0], comparison=comparison, receipt_index=2))
            consumers = {arm: AntPlanningConsumer(self.pilot, arm=arm, score_mode='native_goal_cost', receipt_index=2)
                         for arm in arms}
            for consumer in consumers.values():
                consumer.reset_activity(rgb(1), self.body, rgb(4), self.body)
            for j in range(5):
                for arm, consumer in consumers.items():
                    if j:
                        consumer.observe_executed_block(self.actions[:, j-1].reshape(1, 5, 8),
                            rgb(j+1), self.body, raw_step=5*j)
                    state, prestate, source = consumer.activity_state, consumer.current_prestate, consumer.current_source
                    state_value, prestate_value, received = state.value.clone(), prestate.value.clone(), consumer.current_z.clone()
                    self.host.events.clear()
                    snapshot = consumer.begin_query()
                    torch.testing.assert_close(snapshot.z, offline[j][arm], atol=0, rtol=0)
                    torch.testing.assert_close(snapshot.goal, self.goals[0], atol=0, rtol=0)
                    self.assertEqual((snapshot.raw_step, snapshot.public_version, snapshot.receipt_index), (5*j, j, 2))
                    # Use the same native host and external criterion, starting
                    # independently from the offline factual root and menu.
                    menu = torch.linspace(-.2, .4, 3*2*40).reshape(1, 3, 2, 40).requires_grad_()
                    z = offline[j][arm].expand(3, -1)
                    trajectory = [z]
                    for h in range(2):
                        z, _ = self.host.predict_hidden(z[:, None], menu[:, :, h:h+1].reshape(3, 1, 40))
                        trajectory.append(z)
                    expected_info = dict(predicted_embed_0=torch.stack(trajectory, 1)[None],
                                         goal_embed_0=self.goals[0][:, None, None])
                    expected = self.host.model.criterion(expected_info)
                    info = {}
                    with patch.object(self.host.model, 'criterion', wraps=self.host.model.criterion) as criterion:
                        costs = consumer.get_cost(info, menu)
                    self.assertEqual(criterion.call_count, 1)
                    actual_info = criterion.call_args.args[0]
                    torch.testing.assert_close(actual_info['predicted_embed_0'], expected_info['predicted_embed_0'], atol=0, rtol=0)
                    torch.testing.assert_close(actual_info['goal_embed_0'], expected_info['goal_embed_0'], atol=0, rtol=0)
                    torch.testing.assert_close(costs, expected, atol=0, rtol=0)
                    gradient, = torch.autograd.grad(costs.sum(), menu, retain_graph=True)
                    expected_gradient, = torch.autograd.grad(expected.sum(), menu)
                    torch.testing.assert_close(gradient, expected_gradient, atol=0, rtol=0)
                    separate, = torch.autograd.grad(costs[0, 0], menu)
                    self.assertGreater(separate[:, :1].abs().max().item(), 0)
                    self.assertEqual(torch.count_nonzero(separate[:, 1:]).item(), 0)
                    self.assertIs(consumer.activity_state, state)
                    self.assertIs(consumer.current_prestate, prestate)
                    self.assertIs(consumer.current_source, source)
                    torch.testing.assert_close(state.value, state_value, atol=0, rtol=0)
                    torch.testing.assert_close(prestate.value, prestate_value, atol=0, rtol=0)
                    torch.testing.assert_close(consumer.current_z, received, atol=0, rtol=0)
                    self.assertEqual((consumer.raw_step, consumer.public_version, consumer.arrival_receptions), (5*j, j, j))
                    self.assertEqual(consumer.query_receptions, 0)
                    self.assertEqual(self.host.events.count('read'), 0)
        for arm in MATCHED_ARMS:
            for invalid in (True, False, 0, -1, 71, 1., np.int64(1), '1'):
                with self.subTest(arm=arm, receipt_index=invalid), self.assertRaises(ValueError):
                    AntPlanningConsumer(self.pilot, arm=arm, receipt_index=invalid)
            for boundary in (1, 70):
                self.assertEqual(AntPlanningConsumer(self.pilot, arm=arm, receipt_index=boundary).receipt_index, boundary)
        for arm in ('full', 'no_prep', 'exact_late'):
            with self.assertRaises(ValueError):
                AntPlanningConsumer(self.pilot, arm=arm, receipt_index=1)

    def test_receipt_index_is_a_strict_one_based_index_within_the_requested_prefix(self):
        for comparison in ('history', 'goal'):
            for invalid in (True, False, 0, -1, 1., np.int64(1), '1', 5):
                with self.subTest(comparison=comparison, receipt_index=invalid):
                    with self.assertRaises((TypeError, ValueError)):
                        list(self.pilot.iter_matched_factual_roots(
                            self.episode, (0, 4), self.goals[0], comparison=comparison, receipt_index=invalid))
                    with self.assertRaises((TypeError, ValueError)):
                        self.pilot.matched_factual_roots(
                            self.episode, 4, self.goals[0], comparison=comparison, receipt_index=invalid)
                    with self.assertRaises((TypeError, ValueError)):
                        self.pilot.matched_activity_risk(
                            self.episode, 4, self.goals[0], comparison=comparison, receipt_index=invalid)
            with self.assertRaises((TypeError, ValueError)):
                list(self.pilot.iter_matched_factual_roots(
                    self.episode, (0,), self.goals[0], comparison=comparison, receipt_index=1))

    def test_observed_block_risk_differences_telescope_on_one_factual_record(self):
        pilot = FactualPilot(self.host, first_arrival=True, matched_readout=True)
        receiver = pilot.receiver
        goal_start = receiver.context_width-receiver.goal_width-1
        with torch.no_grad():
            for parameter in pilot.parameters():
                parameter.zero_()
            receiver.prepare_map[0].bias[0] = 1.
            receiver.prepare_map[0].weight[0, 0] = .5
            receiver.prepare_map[0].weight[0, goal_start] = .2
            receiver.prepare_map[-1].weight[:, 0] = .3
            receiver.advance_map[0].weight[0, -384] = 1.
            receiver.advance_map[-1].weight[0, 0] = .5
            pilot.first_arrival_head.linear.weight[0, 0] = .3
            pilot.first_arrival_head.linear.bias.fill_(-.7)
        episode = dict(src=self.episode['src'][:4], packed=self.actions[:, :4], goal=self.goals[0][:, :256])
        early, late = MATCHED_GOAL_ARMS
        for hit in (None, 8):
            observed = np.zeros(21, dtype=int)
            if hit is not None:
                observed[hit] = 1
            whole = matched_observed_block_scores(pilot, episode, observed, roots=(0, 1, 2, 3))
            parts = [matched_observed_block_scores(
                pilot, episode, observed, roots=(0, 1, 2, 3), receipt_index=k) for k in (1, 2, 3)]
            for kind in ('root_nll', 'block_nll'):
                expected = whole[early][kind]-whole[late][kind]
                actual = torch.stack([part[early][kind]-part[late][kind] for part in parts]).sum(0)
                self.assertEqual(tuple(actual.shape), (4,))
                torch.testing.assert_close(actual, expected, rtol=0, atol=8*torch.finfo(actual.dtype).eps)
                for k, part in enumerate(parts, 1):
                    torch.testing.assert_close(part[early][kind][:k], part[late][kind][:k], atol=0, rtol=0)
                    if hit is not None and kind == 'block_nll':
                        self.assertEqual(torch.count_nonzero(part[early][kind][2:]).item(), 0)
                        self.assertEqual(torch.count_nonzero(part[late][kind][2:]).item(), 0)
            self.assertGreater((whole[early]['block_nll']-whole[late]['block_nll']).abs().max().item(), 0)


class PairedReceiptTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.host = TinyHost([])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.pilot = FactualPilot(self.host, first_arrival=True, matched_readout=True)
        # One known history-dependent direction makes a wrong context or
        # bypass observable without training or loading a checkpoint.
        with torch.no_grad():
            receiver = self.pilot.receiver
            for parameter in self.pilot.parameters():
                parameter.zero_()
            receiver.prepare_map[0].bias[0] = 1.
            receiver.prepare_map[0].weight[0, 0] = .5
            receiver.prepare_map[-1].weight[:, 0] = .4
            receiver.advance_map[0].weight[0, -384] = 1.
            receiver.advance_map[-1].weight[0, 0] = .5
            self.pilot.history_readout.weight[:, 0] = .1
            self.pilot.first_arrival_head.linear.weight[0, 0] = .1
            self.pilot.first_arrival_head.linear.bias.fill_(-3.)
        self.body = np.ones((1, 27))
        self.goals = self.host.encode_visual_goal(rgb(7))
        self.actions = torch.full((1, HORIZON + 4, 40), .01)
        self.ep = dict(src=[self.host.prepare_visual(rgb(j), self.body) for j in range(5)],
                       goal=self.goals, packed=self.actions)

    def test_direct_and_later_factual_costs_equal_planner(self):
        for arm in ('full', 'matched_early', 'goal_at_receipt', 'goal_at_query', 'matched_late'):
            consumer = AntPlanningConsumer(self.pilot, arm=arm, score_mode='first_arrival')
            consumer.reset_activity(rgb(0), self.body, rgb(7))
            for j in range(1, 5):
                block = self.actions[:, j-1].reshape(1, 5, 8)
                consumer.observe_executed_block(block, rgb(j), self.body, raw_step=5*j)
                if j >= 3:
                    consumer.begin_query()
                    cost = consumer.get_cost({}, self.actions[:, None, j:j+HORIZON])
                    pair = paired_receipt_failure(self.pilot, self.ep, first=2, root=j, arm=arm)
                    torch.testing.assert_close(pair['factual'], cost, atol=0, rtol=0)
                    if arm == 'matched_late':
                        torch.testing.assert_close(pair['factual'], pair['replaced_gain'], atol=0, rtol=0)
                    else:
                        self.assertFalse(torch.equal(pair['factual'], pair['replaced_gain']))

    def test_no_history_to_second_gain_closes_only_that_path(self):
        with torch.no_grad():
            self.pilot.receiver.prepare_map[0].weight[:, :192].zero_()
        for j in (3, 4):
            roots = self.pilot.paired_receipt_roots(self.ep, 2, j, self.goals, arm='matched_early')
            torch.testing.assert_close(roots['factual'], roots['replaced_gain'], atol=0, rtol=0)
            self.assertFalse(torch.equal(roots['factual'], self.ep['src'][j].base))

    def test_zero_first_gain_uses_identical_native_read_in_both_histories(self):
        from unittest.mock import patch
        # Reset S=0 now gives exactly zero gain. A later gain still responds to S.
        with torch.no_grad():
            self.pilot.receiver.prepare_map[0].bias.zero_()
        read = self.host.read_visual
        def shifted_suffix(source, gain):
            z, cls = read(source, gain)
            return z + .01, cls
        # Make any accidental substitution of the cached stem visible.
        with patch.object(self.host, 'read_visual', side_effect=shifted_suffix):
            _, details = self.pilot.paired_receipt_roots(
                self.ep, 1, 2, self.goals, arm='full', return_diagnostics=True)
        gains = details['second_gain']
        self.assertGreater(gains['factual'].abs().max().item(), 0.)
        torch.testing.assert_close(gains['factual'], gains['replaced_gain'], atol=0, rtol=0)

    def test_second_advance_and_query_share_the_same_direct_history(self):
        from unittest.mock import patch
        recv = self.pilot.receiver
        with patch.object(recv, 'advance', wraps=recv.advance) as advances, \
             patch.object(self.pilot, 'matched_query_root', wraps=self.pilot.matched_query_root) as queries:
            p = paired_receipt_failure(self.pilot, self.ep, 2, 3, arm='matched_early')
        (old1, prep1, z1), (old2, prep2, z2) = [c.args for c in advances.call_args_list[-2:]]
        self.assertIs(old1, old2)
        self.assertIs(prep1.context, prep2.context)
        self.assertFalse(torch.equal(prep1.gain, prep2.gain))
        self.assertFalse(torch.equal(z1, z2))
        self.assertTrue(all(c.args[1] is old1 for c in queries.call_args_list))
        # Trace only loss -> second visual gain -> first received image;
        # a direct query-time history read alone cannot satisfy this check.
        first_received = advances.call_args_list[-4].args[2]
        gain_grad, = torch.autograd.grad((1-p['factual']).square().sum(), prep1.gain, retain_graph=True)
        first_grad, = torch.autograd.grad(prep1.gain, first_received, grad_outputs=gain_grad)
        self.assertGreater(torch.count_nonzero(first_grad).item(), 0)

    def test_rejects_single_receipt_and_missing_future_controls(self):
        with self.assertRaisesRegex(ValueError, 'two consecutive'):
            paired_receipt_failure(self.pilot, self.ep, first=3, root=3)
        with self.assertRaisesRegex(ValueError, 'executed controls'):
            paired_receipt_failure(self.pilot, dict(self.ep, packed=self.actions[:, :4]), 2, 4)

    def test_query_near_deadline_needs_no_future_rgb_or_audit_label(self):
        with torch.no_grad():
            self.pilot.first_arrival_head.linear.weight.zero_()
            self.pilot.first_arrival_head.linear.bias.zero_()
            episode = dict(src=[self.ep['src'][0]] * 70, goal=self.goals,
                           packed=self.actions[:, :1].expand(1, 70, 40))
            risks = paired_receipt_failure(self.pilot, episode, first=68, root=69)
        # At raw345 the real root and one forecast each have hazard 1/2.
        for failure in risks.values():
            torch.testing.assert_close(failure, torch.tensor([[.25]]))

    def test_issued_plan_uses_only_prefix_rgb_and_its_own_future_controls(self):
        raw = 15
        plan = torch.full((1, 4, 40), -.5)
        record, steps = IssuedPrefixTests.record(raw, plan, followed=5)
        evidence = IssuedPlanEvidence.from_log(record, steps)
        ep = dict(src=self.ep['src'][:4], packed=self.actions[:, :3], goal=self.goals)
        loss = paired_issued_plan_loss(self.pilot, ep, 2, evidence)
        laws = paired_plan_distributions(self.pilot, ep, 2, 3, plan)
        for name in laws:
            torch.testing.assert_close(loss[name], evidence.nll(laws[name]), rtol=0, atol=0)
        grad, = torch.autograd.grad(loss['factual'].sum(), self.pilot.receiver.prepare_map[-1].weight)
        self.assertTrue(grad.isfinite().all() and grad.abs().max() > 0)

        # A different unexecuted tail may change the planner's prospective
        # judgment. It cannot change what this same executed prefix teaches.
        other = plan.clone()
        other[:, 1:] += 2
        record, steps = IssuedPrefixTests.record(raw, other, followed=5)
        alternative = IssuedPlanEvidence.from_log(record, steps)
        other_loss = paired_issued_plan_loss(self.pilot, ep, 2, alternative)
        other_laws = paired_plan_distributions(self.pilot, ep, 2, 3, other)
        for name in laws:
            torch.testing.assert_close(other_loss[name], loss[name], rtol=0, atol=0)
            self.assertFalse(torch.equal(laws[name].terminal_survival, other_laws[name].terminal_survival))


class IssuedPrefixTests(unittest.TestCase):
    @staticmethod
    def record(raw, plan, followed, hit=None):
        actions = plan.reshape(1, -1, 8).numpy()
        solve = dict(before_raw_step=raw, public_version=raw//5, selected_normalized_actions=plan.numpy(),
                     selected_raw_execution_actions=actions)
        steps = [dict(raw_step=i, info_success=[[int(i==hit)]],
                      executed_action=actions[:, i-raw-1] if i > raw else np.zeros((1, 8)))
                 for i in range(1, raw+followed+1)]
        return solve, steps

    def test_partial_hit_informs_terminal_truth_but_only_full_blocks_teach_hazards(self):
        plan = torch.zeros(1, 4, 40)
        logits = torch.tensor([[[.1, .7, -.2, .9, -1.]]], requires_grad=True)
        law = first_arrival_distribution(logits)
        no_hit = IssuedPlanEvidence.from_log(*self.record(10, plan, 7))
        partial_hit = IssuedPlanEvidence.from_log(*self.record(10, plan, 7, hit=17))
        self.assertEqual((no_hit.earliest_category, no_hit.latest_category), (2, 5))
        self.assertEqual((partial_hit.earliest_category, partial_hit.latest_category), (2, 2))
        expected = -torch.logsumexp(law.log_probs[..., 2:], -1)
        for e in (no_hit, partial_hit):
            torch.testing.assert_close(e.nll(law), expected)
            grad, = torch.autograd.grad(e.nll(law), logits, retain_graph=True)
            self.assertTrue((grad[..., :2] > 0).all())
            self.assertEqual(torch.count_nonzero(grad[..., 2:]).item(), 0)

    def test_categories_for_prior_hit_observed_hit_and_complete_absence(self):
        plan = torch.zeros(1, 3, 40)
        law = first_arrival_distribution(torch.zeros(1, 1, 4))
        for followed, hit, category in ((0, 8, 0), (10, 17, 2), (15, None, 4)):
            e = IssuedPlanEvidence.from_log(*self.record(10, plan, followed, hit))
            self.assertEqual((e.earliest_category, e.latest_category), (category, category))
            torch.testing.assert_close(e.nll(law), -law.log_probs[..., category])

    def test_later_or_mismatched_actions_do_not_become_plan_labels(self):
        solve, steps = self.record(10, torch.ones(1, 2, 40), 6)
        solve['selected_raw_execution_actions'] = solve['selected_raw_execution_actions'][:, :5]
        with self.assertRaisesRegex(ValueError, 'only through'):
            IssuedPlanEvidence.from_log(solve, steps)
        steps[10]['executed_action'] = np.zeros((1, 8))
        with self.assertRaisesRegex(ValueError, 'differs'):
            IssuedPlanEvidence.from_log(solve, steps[:11])
        with self.assertRaisesRegex(ValueError, 'Nonconsecutive'):
            IssuedPlanEvidence.from_log(solve, steps[1:12])


class CommittedMatchedQueryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.host = TinyHost([])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(21)
            self.pilot = FactualPilot(self.host, matched_readout=True,
                                      matched_query_state='committed')
        with torch.no_grad():
            for parameter in self.pilot.parameters():
                parameter.zero_()
            receiver = self.pilot.receiver
            receiver.prepare_map[0].bias[0] = 1.
            receiver.prepare_map[0].weight[0, 0] = .5
            receiver.prepare_map[-1].weight[:, 0] = .05
            receiver.advance_map[0].weight[0, -384] = 1.
            receiver.advance_map[-1].weight[:, 0] = .1
            self.pilot.history_readout.weight.fill_(1/192)
            self.pilot.scorer[0].weight[0, 0] = .1
            self.pilot.scorer[2].weight[0, 0] = .2
        self.body = np.ones((1, 27), dtype=np.float32)
        self.goal = self.host.prepare_visual(rgb(7), self.body).base
        self.actions = torch.full((1, HORIZON + 3, 40), .01)
        self.values = (1, 2, 4, 8)
        self.episode = dict(src=[self.host.prepare_visual(rgb(v), self.body) for v in self.values],
                            packed=self.actions, y=torch.tensor([1.]))

    def test_opt_in_requires_an_actual_committed_state_and_raw0_stays_objective(self):
        with self.assertRaises(ValueError):
            FactualPilot(TinyHost([]), matched_query_state='committed')
        with self.assertRaises(ValueError):
            FactualPilot(TinyHost([]), matched_readout=True, matched_query_state='other')
        previous = FactualPilot(TinyHost([]), matched_readout=True)
        self.assertEqual(previous.matched_query_state, 'previous')
        state = self.pilot.receiver.initial(1)
        with self.assertRaises(ValueError):
            self.pilot.matched_query_root(self.episode['src'][0].base, state)
        roots = self.pilot.matched_factual_roots(self.episode, 0, self.goal)
        for arm in MATCHED_HISTORY_ARMS:
            torch.testing.assert_close(roots[arm], self.episode['src'][0].base, atol=0, rtol=0)
            consumer = AntPlanningConsumer(self.pilot, arm=arm)
            consumer.reset_activity(rgb(1), self.body, rgb(7), self.body)
            from unittest.mock import patch
            with patch.object(self.pilot, 'matched_query_root', wraps=self.pilot.matched_query_root) as query:
                snapshot = consumer.begin_query()
            self.assertEqual(query.call_count, 0)
            self.assertIs(consumer.activity_state, consumer.current_prestate)
            torch.testing.assert_close(snapshot.z, consumer.current_source.base, atol=0, rtol=0)

    def test_learning_and_planning_use_the_poststate_at_every_query(self):
        from unittest.mock import patch
        for receipt_index in (None, 2):
            with self.subTest(receipt_index=receipt_index):
                expected = {arm: {0: self.episode['src'][0].base} for arm in MATCHED_HISTORY_ARMS}
                for arm in MATCHED_HISTORY_ARMS:
                    state = self.pilot.receiver.initial(1)
                    for j in range(1, 4):
                        rule = arm if receipt_index is None or j == receipt_index else (
                            'matched_late' if j < receipt_index else 'matched_early')
                        prior = state
                        state, z, _ = self.pilot.commit(prior, self.episode, j, self.goal, arm=rule)
                        expected[arm][j] = z + self.pilot.history_readout(state.value)
                        self.assertFalse(torch.equal(expected[arm][j], z + self.pilot.history_readout(prior.value)))
                committed = []
                advance = self.pilot.receiver.advance
                query_root = self.pilot.matched_query_root

                def track_advance(*args):
                    state = advance(*args)
                    committed.append(state)
                    return state

                def track_query(z, prior, committed_state=None):
                    self.assertIs(committed_state, committed[-1])
                    self.assertIsNot(committed_state, prior)
                    result = query_root(z, prior, committed_state=committed_state)
                    torch.testing.assert_close(result, z + self.pilot.history_readout(committed_state.value),
                                               atol=0, rtol=0)
                    return result

                with patch.object(self.pilot.receiver, 'advance', side_effect=track_advance), \
                        patch.object(self.pilot, 'matched_query_root', side_effect=track_query) as query:
                    actual = dict(self.pilot.iter_matched_factual_roots(
                        self.episode, (0, 1, 2, 3), self.goal, receipt_index=receipt_index))
                self.assertEqual(query.call_count, 6 if receipt_index is None else 5)
                for j, by_arm in actual.items():
                    for arm, root in by_arm.items():
                        torch.testing.assert_close(root, expected[arm][j], atol=0, rtol=0)
                risks = self.pilot.matched_activity_risk(self.episode, 3, self.goal, receipt_index=receipt_index)
                for arm in MATCHED_HISTORY_ARMS:
                    _, probability = self.pilot.forecast(self.episode, 3, expected[arm][3], self.goal)
                    torch.testing.assert_close(risks[arm], (probability-self.episode['y']).square(), atol=0, rtol=0)
                    consumer = AntPlanningConsumer(self.pilot, arm=arm, receipt_index=receipt_index)
                    consumer.reset_activity(rgb(1), self.body, rgb(7), self.body)
                    for j in range(1, 4):
                        consumer.observe_executed_block(self.actions[:, j-1].reshape(1, 5, 8),
                            rgb(self.values[j]), self.body, raw_step=5*j)
                        poststate, prestate = consumer.activity_state, consumer.current_prestate
                        state_value, received = poststate.value.clone(), consumer.current_z.clone()
                        source, version = consumer.current_source, consumer.public_version
                        receipts = consumer.arrival_receptions
                        with patch.object(self.pilot, 'matched_query_root', wraps=query_root) as query:
                            snapshot = consumer.begin_query()
                            self.assertIs(query.call_args.kwargs['committed_state'], poststate)
                            torch.testing.assert_close(snapshot.z, expected[arm][j], atol=0, rtol=0)
                            repeated = consumer.begin_query()
                            menu = torch.full((1, 2, 1, 40), .02)
                            consumer.get_cost({}, menu)
                            self.assertEqual(query.call_count, 2)
                        torch.testing.assert_close(repeated.z, snapshot.z, atol=0, rtol=0)
                        torch.testing.assert_close(poststate.value, state_value, atol=0, rtol=0)
                        torch.testing.assert_close(consumer.current_z, received, atol=0, rtol=0)
                        self.assertIs(consumer.activity_state, poststate)
                        self.assertIs(consumer.current_prestate, prestate)
                        self.assertIs(consumer.current_source, source)
                        self.assertEqual((consumer.public_version, consumer.arrival_receptions), (version, receipts))
                        self.assertEqual(consumer.query_receptions, 0)

    def test_late_current_gain_ignores_state_but_query_keeps_state_and_received_paths(self):
        prior = ActivityState(torch.full((1, 192), .2, requires_grad=True))
        window = self.episode['src'][0].base[:, None]
        packed = self.actions[:, :1]
        remaining = torch.tensor([[345/350]])
        prepared = self.pilot.prepare_matched(prior, window, packed, self.goal, remaining, 'matched_late')
        gain_grad, = torch.autograd.grad(prepared.gain.sum(), prior.value, retain_graph=True, allow_unused=True)
        self.assertTrue(gain_grad is None or torch.count_nonzero(gain_grad).item() == 0)
        other = ActivityState(torch.full_like(prior.value, .9))
        late_other = self.pilot.prepare_matched(other, window, packed, self.goal, remaining, 'matched_late')
        torch.testing.assert_close(prepared.gain, late_other.gain, atol=0, rtol=0)
        early = [self.pilot.prepare_matched(s, window, packed, self.goal, remaining, 'matched_early').gain
                 for s in (prior, other)]
        self.assertFalse(torch.equal(*early))
        z, _ = self.host.read_visual(self.episode['src'][1], prepared.gain)
        received = z.detach().requires_grad_(True)
        poststate = self.pilot.receiver.advance(prior, prepared, received)
        root = self.pilot.matched_query_root(received, prior, committed_state=poststate)
        torch.testing.assert_close(root, received + self.pilot.history_readout(poststate.value), atol=0, rtol=0)
        post_grad, = torch.autograd.grad(root.sum(), poststate.value, retain_graph=True)
        state_grad, = torch.autograd.grad(self.pilot.history_readout(poststate.value).sum(), received,
                                        retain_graph=True)
        prior_grad, received_grad = torch.autograd.grad(root.sum(), (prior.value, received))
        self.assertTrue(all(torch.isfinite(g).all() and torch.count_nonzero(g).item() > 0
                            for g in (post_grad, state_grad, prior_grad)))
        torch.testing.assert_close(received_grad, torch.ones_like(received) + state_grad, atol=0, rtol=0)


if __name__ == '__main__': unittest.main()
