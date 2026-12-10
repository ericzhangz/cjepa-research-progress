"""Read existing real same-root branch menus for stateful predictor fitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


RUNS = Path(__file__).resolve().parents[1] / "runs"
PUSHT = (RUNS / "prbd_lewm_tension_20261130/activity_jepa_anchored_geometry_20261206"
         / "independent_branches_20261206")
FOURROOM = RUNS / "prbd_fourroom_preflight_20261202/collect"
STRIDE = 5


@torch.no_grad()
def _encode(host, images):
    return torch.cat([host.encode_rgb(images[i:i + 16]).detach().cpu()
                      for i in range(0, len(images), 16)])


def _pusht_rows(host):
    manifest = json.loads((PUSHT / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "COMPLETED":
        raise ValueError("PushT branch archive is incomplete")
    for entry in manifest["roots"]:
        with np.load(PUSHT / entry["public"], allow_pickle=False) as archive:
            hit = archive["candidate_success"]
            if bool(archive["prefix_hit"]) or not hit.any() or hit.all():
                continue
            anchor, source = int(archive["root"]), int(archive["episode"])
            prefix = archive["prefix_rgb"]
            history_actions = archive["prefix_actions"]
            candidates = archive["candidate_actions"]
            future = archive["candidate_rgb"]
            count, horizon = candidates.shape[:2]
            if (source != entry["episode"] or anchor != entry["root"] or anchor % STRIDE
                    or len(prefix) != anchor // STRIDE + 1 or len(history_actions) != len(prefix) - 1
                    or hit.shape != (count,) or future.shape[:2] != (count, horizon + 1)
                    or not np.all(future[:, 0] == prefix[-1])):
                raise ValueError(f"PushT candidate observations do not match source {source}, raw {anchor}")
            goal = _encode(host, archive["goal_rgb"][None])[0]
            history = _encode(host, prefix)
            images = future[:, 1:].reshape(-1, *future.shape[-3:])
            actual = _encode(host, images).reshape(count, horizon, -1)
        yield dict(source=source, anchor_raw=anchor, history_latents=history,
                   history_actions=torch.from_numpy(history_actions),
                   candidate_actions=torch.from_numpy(candidates), actual=actual,
                   observed=torch.ones((count, horizon), dtype=torch.bool),
                   goal=goal, cost=torch.from_numpy((~hit).astype(np.float32)))


def _fourroom_rows(host):
    with (np.load(FOURROOM / "scorer_inputs.npz", allow_pickle=False) as public,
          np.load(FOURROOM / "evaluation_labels.npz", allow_pickle=False) as truth):
        np.testing.assert_array_equal(public["task_id"], truth["task_id"])
        np.testing.assert_array_equal(public["root_raw"], truth["root_raw"])
        data = {key: public[key] for key in (
            "task_id", "root_raw", "pixels", "goal", "history_steps", "history_raw",
            "prefix_action", "prefix_action_mask", "candidates", "candidate_lengths",
            "candidate_mask", "main_candidate_mask",
        )}
        settled, hit = truth["prefix_success"], truth["future_success"]
        endpoint_raw, endpoint_images = truth["endpoint_raw"], truth["endpoint_pixels"]
        fit_indices = np.flatnonzero(public["split"] == 0)
        for i in fit_indices:
            keep = data["main_candidate_mask"][i] & (data["candidate_lengths"][i] > 0)
            labels = hit[i, keep]
            if settled[i] or not labels.any() or labels.all():
                continue
            source, anchor = int(data["task_id"][i]), int(data["root_raw"][i])
            frames = int(data["history_steps"][i])
            length = int(data["candidate_lengths"][i, keep][0])
            ticks = endpoint_raw - anchor
            if (anchor % STRIDE or length % STRIDE or frames != anchor // STRIDE + 1
                    or not np.all(data["candidate_lengths"][i, keep] == length)
                    or not data["prefix_action_mask"][i, :anchor].all()
                    or not data["candidate_mask"][i, keep, :length].all()
                    or np.any((ticks <= 0) | (ticks > length) | (ticks % STRIDE != 0))):
                raise ValueError(f"FourRoom candidate observations do not match task {source}, raw {anchor}")
            np.testing.assert_array_equal(data["history_raw"][i, :frames], np.arange(0, anchor + 1, STRIDE))
            count, horizon = int(keep.sum()), length // STRIDE
            context = _encode(host, data["pixels"][i, :frames])
            goal = _encode(host, data["goal"][i:i + 1])[0]
            received = host.pack_actions(data["prefix_action"][i, :anchor].reshape(-1, STRIDE, 2))
            candidates = host.pack_actions(data["candidates"][i, keep, :length].reshape(count, horizon, STRIDE, 2))
            images = endpoint_images[i, keep]
            encoded = _encode(host, images.reshape(-1, *images.shape[-3:])).reshape(count, len(ticks), -1)
            actual = context.new_zeros((count, horizon, context.shape[-1]))
            observed = torch.zeros((count, horizon), dtype=torch.bool)
            indices = torch.from_numpy(ticks // STRIDE - 1)
            actual[:, indices] = encoded
            observed[:, indices] = True
            yield dict(source=source, anchor_raw=anchor, history_latents=context,
                       history_actions=received.detach().cpu(), candidate_actions=candidates.detach().cpu(),
                       actual=actual, observed=observed, goal=goal,
                       cost=torch.from_numpy((~labels).astype(np.float32)))


def fourroom_intervention_rows(root, host, split):
    """Read completed same-root FourRoom menus, including all-failure menus."""
    root = Path(root)
    protocol = json.loads((root / "PROTOCOL.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    sources = protocol["source_split"]
    if (protocol["task"] != "fourroom" or protocol["stride_raw"] != STRIDE
            or manifest["status"] != "COMPLETED" or set(sources) != {"fit", "heldout"}
            or set(sources["fit"]) & set(sources["heldout"]) or split not in sources):
        raise ValueError("Expected a complete source-disjoint FourRoom intervention split")
    deadline = protocol["deadline_raw"]
    expected = {(part, source, anchor, condition) for part, ids in sources.items() for source in ids
                for anchor in protocol["roots_raw"] for condition in protocol["conditions"]}
    actual = {(row["split"], row["source"], row["query_raw"], row["condition"]) for row in manifest["rows"]}
    if expected != actual or len(actual) != len(manifest["rows"]):
        raise ValueError("The FourRoom intervention manifest differs from its declared root panel")
    for row in manifest["rows"]:
        if row["split"] != split:
            continue
        source, anchor, condition = row["source"], row["query_raw"], row["condition"]
        count = row["candidates"]
        horizon = (deadline - anchor) // STRIDE
        name = f"task{source:03d}_raw{anchor:03d}_{condition}.npz"
        if (not 0 < anchor < deadline or anchor % STRIDE or deadline % STRIDE or count < 2
                or row["public"] != f"public/{name}" or row["truth"] != f"truth/{name}"):
            raise ValueError(f"Invalid FourRoom shard identity or timing for {name}")
        with (np.load(root / row["public"], allow_pickle=False) as public,
              np.load(root / row["truth"], allow_pickle=False) as truth):
            prefix, goal, future = (public[key] for key in ("prefix_rgb", "goal_rgb", "candidate_rgb"))
            commands, candidates = (public[key] for key in ("prefix_actions", "candidate_actions"))
            hits, flags = truth["future_success"], truth["success"]
            rgb_shape = (224, 224, 3)
            if (prefix.shape != (anchor // STRIDE + 1, *rgb_shape) or goal.shape != rgb_shape
                    or future.shape != (count, horizon, *rgb_shape)
                    or any(image.dtype != np.uint8 for image in (prefix, goal, future))
                    or commands.shape != (anchor, 2) or candidates.shape != (count, deadline - anchor, 2)
                    or not np.isfinite(commands).all() or not np.isfinite(candidates).all()
                    or hits.shape != (count,) or flags.shape != (count, deadline + 1)
                    or hits.dtype != np.bool_ or flags.dtype != np.bool_):
                raise ValueError(f"Invalid FourRoom observations, controls or outcomes for {name}")
            np.testing.assert_array_equal(public["prefix_raw"], np.arange(0, anchor + 1, STRIDE))
            np.testing.assert_array_equal(public["candidate_rgb_raw"], np.arange(anchor + STRIDE, deadline + 1, STRIDE))
            np.testing.assert_array_equal(np.sort(truth["candidate_ids"]), np.arange(count))
            np.testing.assert_array_equal(hits, flags[:, anchor + 1:].any(axis=1))
            context = _encode(host, prefix)
            target = _encode(host, goal[None])[0]
            encoded = _encode(host, future.reshape(-1, *rgb_shape)).reshape(count, horizon, -1)
            history_actions = host.pack_actions(commands.reshape(-1, STRIDE, 2)).detach().cpu()
            candidate_actions = host.pack_actions(candidates.reshape(count, horizon, STRIDE, 2)).detach().cpu()
        if (context.ndim != 2 or target.shape != context.shape[-1:] or encoded.shape[-1] != context.shape[-1]
                or history_actions.shape[:-1] != (len(context) - 1,)
                or candidate_actions.shape[:-1] != (count, horizon)
                or history_actions.shape[-1] != candidate_actions.shape[-1]):
            raise ValueError(f"FourRoom host did not preserve the native block and latent axes for {name}")
        yield dict(source=source, anchor_raw=anchor, condition=condition, history_latents=context,
                   history_actions=history_actions, candidate_actions=candidate_actions,
                   actual=encoded, observed=torch.ones((count, horizon), dtype=torch.bool),
                   goal=target, cost=torch.from_numpy((~hits).astype(np.float32)))


def pusht_intervention_rows(root, host, split):
    """Read the completed raw50 fit archive without filtering its outcomes.

    Commands are nominal issued controls; execution gains remain unavailable to
    the model. All future RGB and task outcomes are offline targets. This atlas
    has no heldout split, including with respect to the distillation sources.
    """
    if split != "fit":
        raise ValueError("The PushT intervention atlas contains fit data only; heldout is absent")
    root = Path(root)
    protocol = json.loads((root / "PROTOCOL.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads((root / "VALIDATION.json").read_text(encoding="utf-8"))
    selection = protocol["source_selection"]
    sources = selection["selected_fit_sources"]
    deadline = protocol["deadline_raw"]
    if (manifest["status"] != "COMPLETED" or validation["status"] != "PASSED"
            or manifest["sources"] != sources or validation["sources"] != sources
            or set(sources) & set(selection["excluded_same_asset_sources"])
            or deadline != 50 or manifest["deadline_raw"] != deadline
            or protocol["candidates"] < 2):
        raise ValueError("Expected a complete, validated, source-disjoint PushT fit atlas")
    expected = {(source, anchor, condition) for source in sources
                for anchor in protocol["anchors_raw"] for condition in protocol["conditions"]}
    actual = {(row["source"], row["anchor_raw"], row["condition"]) for row in manifest["roots"]}
    if expected != actual or len(actual) != len(manifest["roots"]):
        raise ValueError("The PushT intervention archive differs from its declared panel")
    rgb_shape = (224, 224, 3)
    for row in manifest["roots"]:
        source, anchor, condition = row["source"], row["anchor_raw"], row["condition"]
        count = protocol["candidates"]
        horizon = (deadline - anchor) // STRIDE
        name = f"ep{source:03d}_root{anchor:02d}_{condition}.npz"
        if (not 0 <= anchor < deadline or anchor % STRIDE or deadline % STRIDE
                or row["public"] != f"public/{name}" or row["audit"] != f"audit/{name}"
                or row["complete_candidates"] != count
                or row["actual_future_raw_steps"] != deadline - anchor):
            raise ValueError(f"Invalid PushT shard identity or timing for {name}")
        with (np.load(root / row["public"], allow_pickle=False) as public,
              np.load(root / row["audit"], allow_pickle=False) as truth):
            prefix, target, future = (public[key] for key in ("prefix_rgb", "goal_rgb", "candidate_rgb"))
            commands, candidates = (public[key] for key in ("prefix_actions", "candidate_actions"))
            flags = truth["candidate_step_success"]
            hits = public["candidate_success"]
            if (int(public["episode"]) != source or int(public["root"]) != anchor
                    or str(public["condition"].item()) != condition
                    or int(public["deadline_raw"]) != deadline
                    or prefix.shape != (anchor // STRIDE + 1, *rgb_shape)
                    or target.shape != rgb_shape or future.shape != (count, horizon + 1, *rgb_shape)
                    or any(image.dtype != np.uint8 for image in (prefix, target, future))
                    or commands.shape != (anchor // STRIDE, host.action_dim)
                    or candidates.shape != (count, horizon, host.action_dim)
                    or not np.isfinite(commands).all() or not np.isfinite(candidates).all()
                    or flags.shape != (count, deadline - anchor) or hits.shape != (count,)
                    or flags.dtype != np.bool_ or hits.dtype != np.bool_):
                raise ValueError(f"Invalid PushT observations, commands or outcomes for {name}")
            np.testing.assert_array_equal(future[:, 0], np.repeat(prefix[-1:], count, axis=0))
            np.testing.assert_array_equal(public["candidate_raw_indices"], np.arange(anchor, deadline + 1))
            np.testing.assert_array_equal(public["candidate_step_success"], flags)
            np.testing.assert_array_equal(hits, flags.any(axis=1))
            np.testing.assert_array_equal(public["candidate_final_success"], flags[:, -1])
            settled = bool(truth["prefix_success"].any())
            if bool(public["prefix_hit"]) != settled:
                raise ValueError(f"PushT prefix outcome disagrees between public and audit for {name}")
            packed = host.pack_actions(truth["candidate_relative_actions"].reshape(count, horizon, STRIDE, 2))
            candidate_actions = packed.detach().cpu()
            np.testing.assert_allclose(candidate_actions.numpy(), candidates, atol=2e-6, rtol=0)
            history_actions = torch.from_numpy(commands.copy())
            context = _encode(host, prefix)
            goal = _encode(host, target[None])[0]
            encoded = _encode(host, future[:, 1:].reshape(-1, *rgb_shape)).reshape(count, horizon, -1)
            # A task completed before the root is already successful regardless
            # of what its actually observed continuation subsequently does.
            activity_hits = hits | settled
        if (context.ndim != 2 or goal.shape != context.shape[-1:]
                or encoded.shape[-1] != context.shape[-1]
                or len(history_actions) != len(context) - 1):
            raise ValueError(f"PushT host did not preserve native latent and block axes for {name}")
        yield dict(source=source, anchor_raw=anchor, condition=condition, history_latents=context,
                   history_actions=history_actions, candidate_actions=candidate_actions,
                   actual=encoded, observed=torch.ones((count, horizon), dtype=torch.bool),
                   goal=goal, cost=torch.from_numpy((~activity_hits).astype(np.float32)),
                   prefix_hit=settled, deadline_raw=deadline)


def archived_rows(task, host):
    """Yield open fit menus with observed successes and failures at their declared deadline."""
    if task == "pusht":
        return _pusht_rows(host)
    if task == "fourroom":
        return _fourroom_rows(host)
    raise ValueError(f"No image branch archive for task {task!r}")
