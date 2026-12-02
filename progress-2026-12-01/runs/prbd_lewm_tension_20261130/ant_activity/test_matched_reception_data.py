import unittest
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import h5py
import numpy as np
import torch

from matched_reception_data import DEV, FIT, HOLDOUT, goal_cases, goal_labels, partner_episode_id, validate_panel


class Group(dict):
    def __init__(self, episode_id, goal_x):
        super().__init__(
            raw_xy=np.zeros((351, 2)), raw_success=np.ones(351, dtype=np.int8),
            goal_xy=np.array([goal_x, 0.]), goal_rgb=np.full((64, 64, 3), episode_id % 10, dtype=np.uint8))
        self.attrs = {"source_episode_id": episode_id}


class MatchedDataTest(unittest.TestCase):
    def test_one_physical_track_shared_across_declared_goals(self):
        from ant_host import AntVisualSource
        from learn_factual import load_episode

        indices = np.arange(0, 351, 5)
        xy = np.zeros((351, 2))
        xy[1, 0] = 2
        group = dict(raw_xy=xy, raw_indices=indices, pixels=indices[:, None, None, None],
                     proprio=indices[:, None], actions=np.arange(350 * 8).reshape(70, 5, 8))
        goals = [(2, 0), (0, 0)] + [(x, 0) for x in range(4, 34)]

        def encode(rgb, proprio):
            value = torch.as_tensor(proprio).float()
            torch.testing.assert_close(value, torch.as_tensor(rgb).reshape_as(value).float())
            return AntVisualSource(value[:, None], value, value, value[:, None], value)

        for size in (1, 2, 32):
            with self.subTest(size=size):
                host = Mock()
                host.prepare_visual.side_effect = encode
                host.pack_actions.side_effect = lambda raw: raw.reshape(1, 70, 40)
                ep = load_episode(group, host, goals[:size])
                self.assertEqual(ep["packed"].shape, (size, 70, 40))
                self.assertEqual(ep["first"], ([1, 2] + [None] * 30)[:size])
                self.assertEqual(ep["y"].tolist(), ([1, 1] + [0] * 30)[:size])
                self.assertEqual(host.prepare_visual.call_count, len(indices))
                for call, index, src in zip(host.prepare_visual.call_args_list, indices, ep["src"]):
                    self.assertEqual(len(call.args[0]), 1)
                    for field in (src.tokens, src.cls, src.base, src.patches, src.proprio):
                        self.assertEqual(field.shape[0], size)
                        self.assertTrue((field == index).all())
                torch.testing.assert_close(ep["packed"][-1], torch.arange(350 * 8).reshape(70, 40))

    def test_partner_is_an_involution_inside_each_split(self):
        for split in (FIT, DEV, HOLDOUT):
            for i in split:
                partner = partner_episode_id(i)
                self.assertNotEqual(partner, i)
                self.assertIn(partner, split)
                self.assertEqual(partner_episode_id(partner), i)
        with self.assertRaises(ValueError):
            partner_episode_id(FIT[0] - 1)

    def test_threshold_and_reset_boundary_are_factual(self):
        g, other = Group(1559, 0), Group(1560, 2)
        g["raw_xy"][0] = [3, 0]
        g["raw_xy"][3] = [1, 0]  # Exactly one unit from both goals.
        original, paired = dict(goal_labels(g, other)).values()
        self.assertTrue(original.all())
        self.assertEqual(np.flatnonzero(paired[1:]).tolist(), [2])
        g["raw_success"][5] = 0
        with self.assertRaisesRegex(ValueError, "success"):
            list(goal_labels(g, other))
        with self.assertRaisesRegex(ValueError, "partner"):
            list(goal_labels(g, Group(1561, 2)))

    def test_alternate_goal_reuses_only_the_public_track(self):
        pilot = Mock()
        track = dict(src=object(), packed=object(), goal=torch.zeros(1, 256), distance=object())
        pilot.host.encode_visual_goal.return_value = torch.ones(1, 256)
        g, other = Group(1559, 0), Group(1560, 2)
        with patch("learn_first_arrival.public_episode", return_value=track) as encode:
            cases = list(goal_cases(pilot, g, other))
        encode.assert_called_once_with(pilot.host, g)
        self.assertEqual([kind for kind, _, _ in cases], ["original", "paired"])
        self.assertIs(cases[0][1]["goal"], track["goal"])
        self.assertIs(cases[1][1]["goal"], pilot.host.encode_visual_goal.return_value)
        for _, episode, _ in cases:
            self.assertEqual(set(episode), {"src", "packed", "goal"})
            self.assertIs(episode["src"], track["src"])
            self.assertIs(episode["packed"], track["packed"])
        encoded_goal, = pilot.host.encode_visual_goal.call_args.args
        np.testing.assert_array_equal(encoded_goal, other["goal_rgb"][None])

    def test_archive_rejects_relabelled_or_partial_episodes(self):
        with TemporaryDirectory() as tmp, h5py.File(Path(tmp)/"artificial.h5", "w") as f:
            g = f.create_group("episodes/1575")
            g.attrs.update(complete=True, source_episode_id=1575, split="development", declared_raw_budget=350)
            f.attrs["complete"] = True
            with self.assertRaises(ValueError):
                validate_panel(f, [1575])
            g.attrs["split"] = "holdout"
            validate_panel(f, [1575])
            f.attrs["complete"] = False
            with self.assertRaises(ValueError):
                validate_panel(f, [1575])

    def test_failed_holdout_extraction_cannot_publish_partial_or_replace_existing_archive(self):
        importer_dir = Path(__file__).resolve().parent / "original_goal_data"
        with patch.object(sys, "path", [str(importer_dir), *sys.path]):
            import fetch_goal_activity_learning as fetch

        def synthetic_episode(source, episode_id, output, *, split):
            self.assertEqual(source.attrs["artificial"], 1)
            g = output.create_group(f"episodes/{episode_id}")
            g.attrs.update(complete=True, source_episode_id=episode_id, split=split, declared_raw_budget=350)

        with TemporaryDirectory() as tmp:
            source, target = Path(tmp)/"dummy_source.h5", Path(tmp)/"new_panel.h5"
            with h5py.File(source, "w") as f:
                f.attrs["artificial"] = 1
            with patch.object(fetch, "acquire_episode", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    fetch.materialize_matched_holdout(target, source)
            self.assertFalse(target.exists())
            with patch.object(fetch, "acquire_episode", side_effect=synthetic_episode) as copy:
                fetch.materialize_matched_holdout(target, source)
                self.assertEqual([call.args[1] for call in copy.call_args_list], list(HOLDOUT))
            with h5py.File(target) as f:
                validate_panel(f, HOLDOUT)
                self.assertEqual(len(f["episodes"]), len(HOLDOUT))
            with self.assertRaises(FileExistsError):
                fetch.materialize_matched_holdout(target, source)


if __name__ == "__main__":
    unittest.main()
