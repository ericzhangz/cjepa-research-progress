"""Synthetic CPU contracts: no actual host, checkpoint, data or environment."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import learn_matched_reception as learning
from learn_factual import MATCHED_GOAL_ARMS, MATCHED_HISTORY_ARMS
import test_first_arrival_planning as arrival_fixtures


class FakePilot(nn.Module):
    def __init__(self):
        super().__init__()
        self.receiver = nn.Linear(1, 1, bias=False)
        self.history_readout = nn.Linear(1, 1, bias=False)
        self.first_arrival_head = nn.Linear(1, 1, bias=False)
        self.host = nn.Module()
        self.host.entry_adapter = nn.Linear(1, 1, bias=False)
        self.matched_query_state = 'committed'
        with torch.no_grad():
            self.receiver.weight.fill_(.2)
            self.history_readout.weight.fill_(.1)
        self.first_arrival_head.requires_grad_(False)
        self.host.requires_grad_(False)


def score(pilot, episode, labels, *, comparison, single_arm):
    assert comparison == 'history' and labels.shape == (351,) and single_arm in MATCHED_HISTORY_ARMS
    prediction = pilot.receiver(episode['x']) + pilot.history_readout(episode['x'])
    return {single_arm: dict(root_nll=(prediction-labels[-1]).square().reshape(()).expand(70),
                             block_nll=prediction.square().reshape(()).expand(70))}


def cases():
    return [(kind, {'x': torch.tensor([[x]])}, np.full(351, label))
            for kind, x, label in (('original', 1., 0.), ('paired', 2., 1.))]


class MatchedReceptionLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_two_goals_share_one_weighted_update_and_keep_fixed_modules(self):
        pilot = FakePilot()
        before = learning.cpu_state(pilot.first_arrival_head)
        optimizer = torch.optim.Adam(learning.trainable_parameters(pilot), lr=learning.LEARNING_RATE)
        with patch.object(learning, 'matched_observed_block_scores', side_effect=score), \
             patch.object(optimizer, 'step', wraps=optimizer.step) as step:
            row = learning.train_episode(pilot, 'matched_early', cases(), optimizer)
        self.assertEqual((step.call_count, row['optimizer_updates']), (1, 1))
        self.assertAlmostEqual(row['nll'], (.18+.52)/2, places=6)
        self.assertAlmostEqual(row['gradient_before_clip'], 2**.5, places=6)
        self.assertTrue(all(p.grad is None for p in pilot.first_arrival_head.parameters()))
        self.assertTrue(all(p.grad is None for p in pilot.host.parameters()))
        for key, value in before.items():
            torch.testing.assert_close(value, learning.cpu_state(pilot.first_arrival_head)[key], atol=0, rtol=0)

    def test_checkpoint_roundtrip_skips_old_adapters_and_refuses_overwrite(self):
        pilot = FakePilot()
        with tempfile.TemporaryDirectory() as directory:
            learning.save_matched(pilot, 'matched_early', output_dir=directory)
            with patch.object(learning, 'make_pilot', return_value=FakePilot()) as factory:
                restored = learning.load_matched('cpu', 'matched_early', output_dir=directory)
            factory.assert_called_once_with('cpu', matched_readout=True, matched_query_state='committed',
                                            load_receiver=False, load_adapter=False)
            self.assertEqual(restored.matched_reception_arm, 'matched_early')
            self.assertEqual(restored.matched_reception_metadata['updates'], len(learning.FIT))
            self.assertFalse(restored.training)
            self.assertTrue(all(not p.requires_grad for p in restored.parameters()))
            for name in ('receiver', 'history_readout', 'first_arrival_head'):
                for key, value in learning.cpu_state(getattr(pilot, name)).items():
                    torch.testing.assert_close(value, learning.cpu_state(getattr(restored, name))[key], atol=0, rtol=0)
            for key, value in learning.cpu_state(pilot.host.entry_adapter).items():
                torch.testing.assert_close(value, learning.cpu_state(restored.host.entry_adapter)[key], atol=0, rtol=0)
            with self.assertRaises(FileExistsError):
                learning.save_matched(pilot, 'matched_early', output_dir=directory)

    def test_fits_are_independent_and_never_open_development_or_unseen_groups(self):
        class FakeData:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def __getitem__(self, key):
                episode_id = int(key.split('/')[-1])
                assert episode_id in learning.FIT
                return episode_id
        visited = []
        def factual_cases(pilot, group, partner):
            self.assertEqual(partner, learning.partner_episode_id(group))
            visited.append(group)
            return iter(cases())
        def validate(file, ids):
            self.assertIsInstance(file, FakeData)
            self.assertEqual(ids, learning.FIT)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'fit'
            with patch.object(learning, 'make_training_pilot', return_value=FakePilot()), \
                 patch.object(learning, 'goal_cases', side_effect=factual_cases), \
                 patch.object(learning, 'validate_panel', side_effect=validate), \
                 patch.object(learning, 'matched_observed_block_scores', side_effect=score), \
                 patch.object(learning.h5py, 'File', return_value=FakeData()), redirect_stdout(io.StringIO()):
                result = learning.run(device='cpu', output_dir=output)
            self.assertEqual(visited, list(learning.FIT)*2)
            self.assertEqual(result['completed_updates'], {arm: len(learning.FIT) for arm in MATCHED_HISTORY_ARMS})
            self.assertEqual(result['status'], 'completed_two_independent_fits')
            self.assertIn('process_memory_scope', result)
            rows = [json.loads(line) for line in (output/'training.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 2*len(learning.FIT))
            self.assertEqual(rows[0]['nll'], rows[len(learning.FIT)]['nll'])
            left, right = [torch.load(output/f'{arm}.pt', weights_only=True) for arm in MATCHED_HISTORY_ARMS]
            for name in ('receiver', 'history_readout', 'head', 'entry_adapter'):
                for key, value in left[name].items():
                    torch.testing.assert_close(value, right[name][key], atol=0, rtol=0)

    def test_single_arm_preserves_full_credit_scores_and_gradients(self):
        fixture = arrival_fixtures.ObservedBlockTeachingTests()
        fixture.setUp()
        fixture.pilot.matched_query_state = 'committed'
        parameters = learning.trainable_parameters(fixture.pilot)
        for comparison, arms in (('history', MATCHED_HISTORY_ARMS), ('goal', MATCHED_GOAL_ARMS)):
            for receipt in (None, 2):
                kwargs = dict(roots=(0, 1, 2, 3), comparison=comparison, receipt_index=receipt)
                both = learning.matched_observed_block_scores(fixture.pilot, fixture.episode, np.zeros(21), **kwargs)
                for arm in arms:
                    with self.subTest(comparison=comparison, receipt=receipt, arm=arm):
                        with patch.object(fixture.pilot, 'commit', wraps=fixture.pilot.commit) as commits:
                            one = learning.matched_observed_block_scores(fixture.pilot, fixture.episode, np.zeros(21),
                                                                        **kwargs, single_arm=arm)
                        self.assertEqual(list(one), [arm])
                        self.assertEqual([call.args[2] for call in commits.call_args_list], [1, 2, 3])
                        for kind in ('root_nll', 'block_nll'):
                            torch.testing.assert_close(one[arm][kind], both[arm][kind], atol=0, rtol=0)
                        full_grad = torch.autograd.grad(sum(both[arm].values()).mean(), parameters,
                                                        retain_graph=True, allow_unused=True)
                        one_grad = torch.autograd.grad(sum(one[arm].values()).mean(), parameters, allow_unused=True)
                        for left, right in zip(full_grad, one_grad):
                            if left is None:
                                self.assertIsNone(right)
                            else:
                                torch.testing.assert_close(left, right, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
