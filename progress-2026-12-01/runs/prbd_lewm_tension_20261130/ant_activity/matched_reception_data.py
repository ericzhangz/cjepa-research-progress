"""Factual tracks and reset-declared goals for the matched early/late comparison."""
from pathlib import Path

import numpy as np


PANEL_DIR = Path(__file__).resolve().parent / "original_goal_data"
DATA = PANEL_DIR / "goal_activity_learning.h5"
HOLDOUT_DATA = PANEL_DIR / "matched_reception_holdout.h5"
FIT = tuple(range(1559, 1571))
DEV = tuple(range(1571, 1575))
HOLDOUT = tuple(range(1575, 1591))
SPLITS = {"fit": FIT, "development": DEV, "holdout": HOLDOUT}


def partner_episode_id(episode_id):
    for ids in SPLITS.values():
        if episode_id in ids:
            return ids[ids.index(episode_id) ^ 1]
    raise ValueError(f"Episode {episode_id} is outside the declared panel")


def validate_panel(file, ids):
    """Reject a partial extraction or misassigned split before scoring activity."""
    if not file.attrs.get("complete", False):
        raise ValueError("Incomplete activity archive")
    for episode_id in ids:
        group = file[f"episodes/{episode_id}"]
        if (not group.attrs.get("complete", False)
                or group.attrs["source_episode_id"] != episode_id
                or episode_id not in SPLITS.get(group.attrs["split"], ())
                or group.attrs["declared_raw_budget"] != 350):
            raise ValueError(f"Invalid episode or split for {episode_id}")


def goal_labels(group, partner_group):
    """Score two goals on the same executed controls. Geometry is scorer-only."""
    if partner_episode_id(int(group.attrs["source_episode_id"])) != partner_group.attrs["source_episode_id"]:
        raise ValueError("Expected the consecutive partner in the same split")
    xy = group["raw_xy"][:]
    own_goal, other_goal = (g["goal_xy"][:] for g in (group, partner_group))
    if (xy.shape != (351, 2) or own_goal.shape != (2,) or other_goal.shape != (2,)
            or not all(np.isfinite(a).all() for a in (xy, own_goal, other_goal))):
        raise ValueError("Need finite target coordinates and 351 real positions for scoring")
    original = group["raw_success"][:]
    if original.shape != (351,) or not np.isin(original, [0, 1]).all():
        raise ValueError("Expected 351 recorded success flags")
    if not np.array_equal(original[1:], np.linalg.norm(xy[1:] - own_goal, axis=1) <= 1):
        raise ValueError("Recorded post-control success differs from the task criterion")
    # Both consumers start the cumulative event at the first executed control.
    yield "original", original
    yield "paired", np.linalg.norm(xy - other_goal, axis=1) <= 1


def goal_cases(pilot, group, partner_group):
    """Encode the public track once; only the declared goal varies between cases."""
    import torch
    from learn_first_arrival import public_episode

    track = public_episode(pilot.host, group)
    for kind, labels in goal_labels(group, partner_group):
        with torch.no_grad():
            goal = (track["goal"] if kind == "original"
                    else pilot.host.encode_visual_goal(partner_group["goal_rgb"][:][None]))
        yield kind, {"src": track["src"], "packed": track["packed"], "goal": goal}, labels
