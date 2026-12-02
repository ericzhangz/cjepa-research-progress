"""Same-deadline contracts on synthetic CPU inputs, without a real host/run."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from learn_factual import FactualPilot, MATCHED_ARMS, MATCHED_HISTORY_ARMS
from learn_first_arrival import (IssuedPlanEvidence, paired_same_deadline_scores,
                                 predicted_path, read)
from test_matched_planning import TinyHost, rgb


class StreamHost(TinyHost):
    def pack_actions(self, actions):
        self.events.append('pack')
        return actions.reshape(len(actions), -1, 40)


class ScaledHost(StreamHost):
    def pack_actions(self, actions):
        return super().pack_actions((actions-10)/2)


class SameDeadlineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.host = StreamHost([])
        self.pilot = self.make_pilot(self.host)

    @staticmethod
    def make_pilot(host):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31)
            pilot = FactualPilot(host, first_arrival=True, matched_readout=True,
                                  matched_query_state='committed')
        with torch.no_grad():
            for parameter in pilot.parameters(): parameter.zero_()
            receiver = pilot.receiver
            receiver.prepare_map[0].bias[0] = 1.
            receiver.prepare_map[0].weight[0, 0] = .5
            receiver.prepare_map[-1].weight[:, 0] = .1
            receiver.advance_map[0].weight[0, -384] = 1.
            receiver.advance_map[-1].weight[:, 0] = .1
            pilot.history_readout.weight.fill_(.002)
            head = pilot.first_arrival_head
            head.linear.weight[0, 0] = .07
            head.linear.weight[0, head.ELAPSED_FRACTION] = .8
            head.linear.weight[0, head.ROOT_REMAINING] = .1
            head.linear.weight[0, head.IS_ROOT] = .3
            head.linear.bias.fill_(-1.)
        return pilot

    @staticmethod
    def record(root=1, *, followed=10, hit=None, blocks=4, scaled=False, activity_id='actual_run:declared_goal'):
        plan = np.arange(blocks*40, dtype=np.float32).reshape(1, blocks, 40)/100
        queue = plan.reshape(1, -1, 8).copy()
        if scaled: queue = 2*queue + 10
        raw = 5*root
        steps = [dict(raw_step=i, info_success=[[int(i == hit)]],
                      executed_action=queue[:, i-raw-1].copy() if i > raw else np.zeros((1, 8)))
                 for i in range(1, raw+followed+1)]
        solve = dict(before_raw_step=raw, public_version=root,
                     selected_normalized_actions=plan, selected_raw_execution_actions=queue)
        evidence = IssuedPlanEvidence.from_log(solve, steps, activity_id=activity_id)
        return evidence, solve, steps

    def test_earlier_controls_are_required_only_for_bound_replay(self):
        _, solve, steps = self.record(root=1)
        for step in steps[:5]:
            del step['executed_action']
        evidence = IssuedPlanEvidence.from_log(solve, steps)
        self.assertIsNone(evidence.raw_actions)
        with self.assertRaisesRegex(ValueError, 'control per step'):
            IssuedPlanEvidence.from_log(solve, steps, activity_id='bound')

    def episode(self, evidence, host=None):
        host = self.host if host is None else host
        mid = evidence.root+1
        body = np.ones((1, 27))
        return dict(activity_id=evidence.activity_id,
            src=[host.prepare_visual(rgb(2*j+1), body) for j in range(mid+1)],
            goal=host.encode_visual_goal(rgb(7)),
            packed=host.pack_actions(torch.as_tensor(evidence.raw_actions[:, :5*mid], dtype=torch.float32)))

    def actual_root(self, ep, root, arm):
        if not root: return ep['src'][0].base
        if arm == 'full': return self.pilot.replay(ep, root, ep['goal'])[1]
        comparison = 'history' if arm in MATCHED_HISTORY_ARMS else 'goal'
        return next(self.pilot.iter_matched_factual_roots(ep, (root,), ep['goal'],
                    comparison=comparison, single_arm=arm))[1][arm]

    def test_native_two_block_and_midpoint_one_block_match_for_all_existing_arms(self):
        evidence, _, _ = self.record(hit=13)
        ep = self.episode(evidence)
        plan = torch.as_tensor(evidence.plan)
        for arm in ('full', *MATCHED_ARMS):
            with self.subTest(arm=arm):
                result = paired_same_deadline_scores(self.pilot, ep, evidence, arm=arm)
                pre = self.actual_root(ep, 1, arm)
                roots = self.pilot.paired_receipt_roots(ep, 1, 2, ep['goal'], arm=arm)
                laws = dict(pre=read(self.pilot.first_arrival_head, predicted_path(self.pilot, pre, plan[:, :2]), ep, 1))
                laws.update({('post' if name == 'factual' else 'replaced'):
                    read(self.pilot.first_arrival_head, predicted_path(self.pilot, z, plan[:, 1:2]), ep, 2)
                    for name, z in roots.items()})
                self.assertEqual((result['root'], result['midpoint_root'], result['deadline_raw']), (1, 2, 15))
                self.assertTrue(result['path_available'])
                for name, law in laws.items():
                    torch.testing.assert_close(result[name+'_failure'], law.terminal_survival, atol=0, rtol=0)
                    torch.testing.assert_close(result[name+'_brier'], law.terminal_survival.square(), atol=0, rtol=0)
                    torch.testing.assert_close(result[name+'_nll'], -torch.logsumexp(law.log_probs[..., :-1], -1), atol=0, rtol=0)
                if arm == 'matched_late':
                    torch.testing.assert_close(result['post_failure'], result['replaced_failure'], atol=0, rtol=0)
                else:
                    self.assertFalse(torch.equal(result['post_failure'], result['replaced_failure']))

    def test_real_context_is_shared_and_only_the_issued_two_blocks_enter_prediction(self):
        evidence, _, _ = self.record()
        ep = self.episode(evidence)
        with patch.object(self.pilot.receiver, 'advance', wraps=self.pilot.receiver.advance) as advance, \
                patch.object(self.host, 'predict', wraps=self.host.predict) as predict:
            result = paired_same_deadline_scores(self.pilot, ep, evidence)
        left, right = advance.call_args_list[-2:]
        self.assertIs(left.args[0], right.args[0])
        self.assertIs(left.args[1].context, right.args[1].context)
        expected = [0, 1, 1, 1]
        self.assertEqual(len(predict.call_args_list), len(expected))
        for call, block in zip(predict.call_args_list, expected):
            torch.testing.assert_close(call.args[1], torch.as_tensor(evidence.plan[:, block:block+1]), atol=0, rtol=0)
        p, q = result['pre_failure'], result['post_failure']
        y = result['failed_by_deadline']
        torch.testing.assert_close(result['pre_brier']-result['post_brier'], (p-q)*(p+q-2*y))
        gradient, = torch.autograd.grad(result['post_brier'].sum(), self.pilot.receiver.prepare_map[-1].weight)
        self.assertTrue(torch.isfinite(gradient).all() and torch.count_nonzero(gradient).item() > 0)

    def test_prior_first_block_second_block_and_absent_hits_share_the_same_forward(self):
        outputs = []
        for hit, settled_issue, settled_mid, failed in ((3, True, True, 0.), (8, False, True, 0.),
                                                       (15, False, False, 0.), (None, False, False, 1.)):
            evidence, _, _ = self.record(hit=hit)
            result = paired_same_deadline_scores(self.pilot, self.episode(evidence), evidence)
            self.assertEqual(result['settled_by_issue'], settled_issue)
            self.assertEqual(result['settled_by_midpoint'], settled_mid)
            self.assertEqual(result['failed_by_deadline'].item(), failed)
            for name in ('pre', 'post', 'replaced'):
                self.assertTrue(torch.isfinite(result[name+'_nll']).all())
            outputs.append(result)
        for other in outputs[1:]:
            for name in ('pre', 'post', 'replaced'):
                torch.testing.assert_close(other[name+'_failure'], outputs[0][name+'_failure'], atol=0, rtol=0)

    def test_raw0_has_no_prior_receipt_and_known_zero_root_mass(self):
        evidence, _, _ = self.record(root=0, hit=7)
        ep = self.episode(evidence)
        result = paired_same_deadline_scores(self.pilot, ep, evidence, arm='matched_early')
        self.assertFalse(result['path_available'])
        self.assertFalse(result['settled_by_issue'])
        torch.testing.assert_close(result['post_failure'], result['replaced_failure'], atol=0, rtol=0)
        law = read(self.pilot.first_arrival_head, predicted_path(self.pilot, ep['src'][0].base,
                   torch.as_tensor(evidence.plan[:, :2])), ep, 0)
        self.assertEqual(law.probabilities[0, 0, 0].item(), 0.)

    def test_deadline_images_later_commands_and_later_hits_are_unused(self):
        evidence, _, _ = self.record(followed=15, hit=16)
        ep = self.episode(evidence)
        original = paired_same_deadline_scores(self.pilot, ep, evidence)
        self.assertEqual(original['failed_by_deadline'].item(), 1.)
        other = copy.deepcopy(evidence)
        other.plan[:, 2:] += 100
        other.raw_actions[:, 15:] = np.nan
        other.raw_success[16:] = 1
        extended = dict(ep, src=ep['src']+[SimplePoison()],
                        packed=torch.cat((ep['packed'], torch.full((1, 4, 40), float('nan'))), 1))
        changed = paired_same_deadline_scores(self.pilot, extended, other)
        for name in ('pre', 'post', 'replaced'):
            for term in ('failure', 'brier', 'nll'):
                torch.testing.assert_close(changed[name+'_'+term], original[name+'_'+term], atol=0, rtol=0)

    def test_rejects_unbound_mismatched_or_incomplete_factual_evidence(self):
        evidence, solve, steps = self.record()
        ep = self.episode(evidence)
        with self.assertRaisesRegex(ValueError, 'activity_id'):
            paired_same_deadline_scores(self.pilot, dict(ep, activity_id='different_run'), evidence)
        unbound = IssuedPlanEvidence.from_log(solve, steps)
        with self.assertRaisesRegex(ValueError, 'activity_id'):
            paired_same_deadline_scores(self.pilot, ep, unbound)
        partial, _, _ = self.record(followed=9, hit=13)
        with self.assertRaisesRegex(ValueError, 'completely executed'):
            paired_same_deadline_scores(self.pilot, self.episode(partial), partial)
        missing = copy.deepcopy(evidence)
        missing.raw_success = missing.raw_success[:-1]
        with self.assertRaisesRegex(ValueError, 'dense'):
            paired_same_deadline_scores(self.pilot, ep, missing)
        with self.assertRaisesRegex(ValueError, 'midpoint'):
            paired_same_deadline_scores(self.pilot, dict(ep, src=ep['src'][:2]), evidence)

    def test_normalized_and_environment_actions_are_checked_using_the_host(self):
        host = ScaledHost([])
        pilot = self.make_pilot(host)
        evidence, _, _ = self.record(scaled=True)
        ep = self.episode(evidence, host)
        result = paired_same_deadline_scores(pilot, ep, evidence)
        self.assertTrue(torch.isfinite(result['pre_nll']).all())
        bad_plan = copy.deepcopy(evidence)
        bad_plan.plan[:, :2] = bad_plan.raw_actions[:, 5:15].reshape(1, 2, 40)
        with self.assertRaisesRegex(ValueError, 'action units'):
            paired_same_deadline_scores(pilot, ep, bad_plan)
        with self.assertRaisesRegex(ValueError, 'action units'):
            paired_same_deadline_scores(pilot, dict(ep, packed=ep['packed']+.1), evidence)

    def test_final_two_blocks_need_no_deadline_image(self):
        evidence, _, _ = self.record(root=68, blocks=2, hit=350)
        ep = self.episode(evidence)
        self.assertEqual(len(ep['src']), 70)  # raw345 is last input; raw350 is label-only.
        result = paired_same_deadline_scores(self.pilot, ep, evidence)
        self.assertEqual(result['deadline_raw'], 350)
        self.assertEqual(result['failed_by_deadline'].item(), 0.)
        invalid = copy.deepcopy(evidence)
        invalid.root = 69
        with self.assertRaisesRegex(ValueError, 'two completely'):
            paired_same_deadline_scores(self.pilot, ep, invalid)


class SimplePoison:
    @property
    def base(self):
        raise AssertionError('The deadline image must never enter prediction')


if __name__ == '__main__': unittest.main()
