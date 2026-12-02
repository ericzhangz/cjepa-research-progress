"""Synthetic CPU checks; no source HDF5, real host, checkpoint or optimizer."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from learn_factual import FactualPilot, MATCHED_HISTORY_ARMS
from learn_first_arrival import matched_observed_block_scores, predicted_path, read
from report_matched_reception import (FIRST_RECEIPTS, ROOTS, clock_score, evaluate_case,
    event_categories, fit_clock, main, paired_diagnostics, score_distribution, summarize)
from test_matched_planning import TinyHost, rgb


def labels(first=None):
    result = np.zeros(351, dtype=np.int64)
    if first is not None:
        result[first] = 1
    return result


class ClockAndManifestTests(unittest.TestCase):
    def test_clock_uses_fit_risk_sets_and_structural_raw0(self):
        clock = fit_clock([('original', labels(8)), ('paired', labels()),
                           ('original', labels(8)), ('paired', labels())], (1, 2))
        self.assertEqual(clock['fit_episodes'], [1, 2])
        self.assertEqual(clock['by_root'][0]['root_probability'], 0)
        self.assertAlmostEqual(clock['by_root'][2]['root_probability'], 2.5/5)
        self.assertAlmostEqual(clock['by_root'][1]['conditional_hazard'], 2.5/5)
        self.assertEqual(clock['inputs'], ['root_clock'])
        for j in ROOTS:
            self.assertEqual(clock_score(clock, 'original', j, 2)['probabilities'],
                             clock_score(clock, 'paired', j, 2)['probabilities'])
        before = copy.deepcopy(clock)
        for kind in ('original', 'paired'):
            for j, category in enumerate(event_categories(labels(17))):
                row = clock_score(clock, kind, j, category)
                self.assertTrue(np.isfinite([row['nll'], row['root_nll'], row['block_nll'], row['brier']]).all())
                self.assertAlmostEqual(sum(row['probabilities']), 1.)
                self.assertAlmostEqual(row['nll'], row['root_nll']+row['block_nll'])
        self.assertEqual(clock, before)
        flags = labels()
        flags[0] = 1
        self.assertEqual(event_categories(flags), [2]*70)
        with self.assertRaises(ValueError):
            event_categories(np.zeros(350))

    def test_cli_dev_never_opens_holdout_and_writes_only_one_report(self):
        import h5py
        opened, validated, loaded, fitted = [], [], [], []
        class Panel(dict):
            def __enter__(self): return self
            def __exit__(self, *args): return False
        panels = {'fit.h5': Panel({f'episodes/{j}': {'id': j} for j in range(1, 5)}),
                  'unopened_holdout.h5': Panel({f'episodes/{j}': {'id': j} for j in (5, 6)})}
        def open_panel(path, mode):
            self.assertEqual(mode, 'r')
            opened.append(str(path))
            return panels[str(path)]
        def validate(panel, ids):
            validated.append(tuple(ids))
            self.assertTrue(all(f'episodes/{j}' in panel for j in ids))
        def goals(group, partner):
            return [('original', labels(8)), ('paired', labels())]
        def fit_goals(group, partner):
            fitted.append(group['id'])
            return goals(group, partner)
        data = SimpleNamespace(DATA=Path('fit.h5'), HOLDOUT_DATA=Path('unopened_holdout.h5'),
            FIT=(1, 2), DEV=(3, 4), HOLDOUT=(5, 6), validate_panel=validate,
            partner_episode_id=lambda j: j+1 if j % 2 else j-1, goal_labels=fit_goals,
            goal_cases=lambda pilot, group, partner: [(kind, {}, y) for kind, y in goals(group, partner)])
        def load(device, arm, *, output_dir):
            loaded.append(arm)
            return SimpleNamespace(matched_query_state='committed', matched_reception_arm=arm,
                matched_reception_metadata=dict(schema='matched_reception', arm=arm, fit_episodes=[1, 2],
                    matched_query_state='committed', seed=0, updates=2, calibrated_head_source='shared_fit_only.pt'))
        def scores(pilot, ep, y, arm):
            clock = fit_clock([('original', labels(8)), ('paired', labels())], (1,))
            return [dict(program=program, root=j, raw_root=5*j,
                         **clock_score(clock, 'original', j, category))
                    for j, category in enumerate(event_categories(y)) for program in (arm, 'zero_write')]
        def diagnostics(*args):
            return [dict(first_receipt=j, category=2, gain_delta_l2=0., second_received_delta_l2=0.,
                         nll_reduction=dict(visual=0., state=0., interaction=0.),
                         query_root_delta_l2=0., replaced_minus_factual={key: 0. for key in
                         ('nll', 'root_nll', 'block_nll', 'brier')}) for j in FIRST_RECEIPTS]
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)/'finite_report'
            argv = ['--run-dir', str(Path(temporary)/'weights'), '--output', str(out)]
            with patch.dict(sys.modules, {'matched_reception_data': data,
                    'learn_matched_reception': SimpleNamespace(load_matched=load)}), \
                    patch.object(h5py, 'File', side_effect=open_panel), \
                    patch('report_matched_reception.evaluate_case', side_effect=scores), \
                    patch('report_matched_reception.paired_diagnostics', side_effect=diagnostics):
                report = main(argv)
                with self.assertRaises(FileExistsError):
                    main(argv)
            self.assertEqual(loaded, list(MATCHED_HISTORY_ARMS))
            self.assertEqual(opened, ['fit.h5', 'fit.h5', 'fit.h5'])
            self.assertEqual(validated, [(1, 2), (3, 4), (3, 4)])
            self.assertEqual(fitted, [1, 2])
            self.assertEqual(report['clock']['fit_episodes'], [1, 2])
            self.assertEqual(report['rows'], 2*2*70*5)
            self.assertEqual(report['interventions'], 2*2*2*4)
            self.assertEqual(len(report['summary']['trained_arm_contrasts']), 4)
            self.assertEqual(json.loads((out/'manifest.json').read_text(encoding='utf-8'))['status'], 'complete')
            self.assertIn('Krichevsky', (out/'REPORT.md').read_text(encoding='utf-8'))
            self.assertTrue(all(len(row['episodes']) == 2 for row in report['summary']['exchange_pairs']))


class FactualScoreTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.host = TinyHost([])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(25)
            self.pilot = FactualPilot(self.host, first_arrival=True, matched_readout=True,
                                      matched_query_state='committed')
        with torch.no_grad():
            for parameter in self.pilot.parameters(): parameter.zero_()
            receiver = self.pilot.receiver
            receiver.prepare_map[0].bias[0] = 1.
            receiver.prepare_map[0].weight[0, 0] = .5
            receiver.prepare_map[-1].weight[:, 0] = .05
            receiver.advance_map[0].weight[0, -384] = 1.
            receiver.advance_map[-1].weight[:, 0] = .1
            self.pilot.history_readout.weight.fill_(.01)
            self.pilot.first_arrival_head.linear.weight[0, 0] = .02
            self.pilot.first_arrival_head.linear.bias.fill_(-2.)
        body = np.ones((1, 27))
        self.ep = dict(src=[self.host.prepare_visual(rgb(j+1), body) for j in range(71)],
            goal=self.host.encode_visual_goal(rgb(7)), packed=torch.full((1, 70, 40), .01))
        self.success = labels(10)

    def test_scores_equal_the_existing_teaching_and_zero_means_literal_base(self):
        with torch.no_grad():
            reference = matched_observed_block_scores(self.pilot, self.ep, self.success, comparison='history')
        for arm in MATCHED_HISTORY_ARMS:
            rows = evaluate_case(self.pilot, self.ep, self.success, arm)
            self.assertEqual(len(rows), 140)
            actual = [r for r in rows if r['program'] == arm]
            zero = [r for r in rows if r['program'] == 'zero_write']
            for j, row in enumerate(actual):
                self.assertAlmostEqual(row['root_nll'], float(reference[arm]['root_nll'][j]), places=6)
                self.assertAlmostEqual(row['block_nll'], float(reference[arm]['block_nll'][j]), places=6)
                self.assertAlmostEqual(row['nll'], row['root_nll']+row['block_nll'], places=6)
                self.assertAlmostEqual(sum(row['probabilities']), 1., places=6)
                law = read(self.pilot.first_arrival_head, predicted_path(self.pilot,
                    self.ep['src'][j].base, self.ep['packed'][:, j:j+1]), self.ep, j)
                expected = score_distribution(law, row['category'])
                self.assertEqual(zero[j], dict(root=j, raw_root=5*j, program='zero_write', **expected))
            self.assertEqual(actual[0]['probabilities'][0], 0.)
            self.assertNotEqual(actual[2]['probabilities'], zero[2]['probabilities'])

    def test_optional_diagnostics_preserve_defaults_and_close_the_late_edge(self):
        for arm in MATCHED_HISTORY_ARMS:
            original = self.pilot.paired_receipt_roots(self.ep, 1, 2, self.ep['goal'], arm=arm)
            roots, detail = self.pilot.paired_receipt_roots(self.ep, 1, 2, self.ep['goal'], arm=arm,
                                                         return_diagnostics=True)
            self.assertEqual(set(original), {'factual', 'replaced_gain'})
            for name in original:
                torch.testing.assert_close(original[name], roots[name], atol=0, rtol=0)
            self.assertEqual((detail['first'], detail['second']), (1, 2))
            report = paired_diagnostics(self.pilot, self.ep, self.success, arm)
            self.assertEqual([r['first_receipt'] for r in report], list(FIRST_RECEIPTS))
            for row in report:
                self.assertTrue(row['same_second_observation'])
                self.assertEqual(len(row['gain']['factual']), 192)
                self.assertEqual(len(row['second_received_delta']), 384)
                parts = row['nll_reduction']
                self.assertAlmostEqual(sum(parts.values()), row['replaced_minus_factual']['nll'])
                if arm == 'matched_late':
                    self.assertEqual(row['gain_delta_l2'], 0.)
                    self.assertEqual(row['second_received_delta_l2'], 0.)
                    self.assertEqual(row['query_root_delta_l2'], 0.)
                    self.assertEqual(row['replaced_minus_factual']['nll'], 0.)
                    self.assertEqual(parts, dict(visual=0., state=0., interaction=0.))
                else:
                    self.assertGreater(row['gain_delta_l2'], 0.)
                    self.assertGreater(row['second_received_delta_l2'], 0.)

    def test_crossed_queries_swap_only_the_selected_consumer_input(self):
        arm = 'matched_early'
        root = FIRST_RECEIPTS[0] + 1
        row = paired_diagnostics(self.pilot, self.ep, self.success, arm)[0]
        _, detail = self.pilot.paired_receipt_roots(self.ep, root-1, root, self.ep['goal'],
                                                    arm=arm, return_diagnostics=True)
        category = event_categories(self.success)[root]
        for score, visual, state in (('restore_visual', 'factual', 'replaced_gain'),
                                     ('restore_state', 'replaced_gain', 'factual')):
            committed = detail['query_history'][state][1].value
            mixed = detail['second_received'][visual] + self.pilot.history_readout(committed)
            path = predicted_path(self.pilot, mixed, self.ep['packed'][:, root:root+1])
            self.assertEqual(row['scores'][score], score_distribution(read(
                self.pilot.first_arrival_head, path, self.ep, root), category))
        self.assertNotEqual(row['scores']['restore_visual']['probabilities'],
                            row['scores']['restore_state']['probabilities'])
        self.assertNotEqual(row['scores']['restore_state']['probabilities'],
                            row['scores']['replaced_gain']['probabilities'])
        with torch.no_grad():
            self.pilot.history_readout.weight.zero_()
        for row in paired_diagnostics(self.pilot, self.ep, self.success, arm):
            self.assertEqual(row['scores']['restore_visual'], row['scores']['factual'])
            self.assertEqual(row['scores']['restore_state'], row['scores']['replaced_gain'])
            self.assertEqual(row['nll_reduction']['state'], 0.)
            self.assertEqual(row['nll_reduction']['interaction'], 0.)


if __name__ == '__main__': unittest.main()
