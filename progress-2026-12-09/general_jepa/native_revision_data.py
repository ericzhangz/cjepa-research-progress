"""Prepare source-disjoint factual trajectories and same-root candidate supervision.

Inputs stop at the recorded query. Later latents, costs and hit flags are offline
targets. Missing real latents use an explicit mask, including crossed Ant tails.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from general_jepa.lewm_rollout import _native_module
from general_jepa.scoring import euclidean_values, path_cost


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "general_jepa/results"
PRESSURE = RESULTS / "zero_drift_additive_potential_20261208"
ANT_RUNTIME = ROOT / "runs/prbd_lewm_tension_20261130/ant_activity"
ANT_ARCHIVE = ANT_RUNTIME / "original_goal_data"
STRIDE = 5
PUSHT_QUERY = 4
PUSHT_HORIZON = 4
BATCH_FRAMES = 64


def _row(source, condition, history, goal_id, goal, prefix, received, candidates,
         actual, available, *, cost=None, hit=None, settled=False, factual_index=None):
    if not bool(available[:, 0].all()):
        raise ValueError("Every candidate needs its observed first transition")
    return dict(source=int(source), condition=condition, history=int(history), goal_id=int(goal_id),
                goal=goal, history_latents=prefix, history_actions=received,
                candidate_actions=candidates, actual_first=actual[:, 0],
                actual_later=actual[:, 1:], actual_later_mask=available[:, 1:],
                goal_cost=cost, goal_hit=hit, goal_settled=bool(settled),
                candidate_factual_index=factual_index)


def _pusht_logged_rows(path):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if packet["task"] != "pusht" or packet["metadata"]["raw_steps_per_block"] != STRIDE:
        raise ValueError("Expected the normalized long-horizon PushT packet")
    for split in ("fit", "dev"):
        for record in packet[split]:
            source = record["source_id"]
            states = record["states"]
            actions = record["actions"].reshape(-1, STRIDE * 2)
            # A fixed interior hindsight goal keeps both approach and post-goal
            # observations when the actual log extends far enough.
            end = min(len(actions), PUSHT_QUERY + PUSHT_HORIZON)
            goal_index = min(end - 1, PUSHT_QUERY + 2)
            if goal_index <= PUSHT_QUERY or len(states) != len(actions) + 1:
                raise ValueError("Logged PushT source lacks the declared factual horizon")
            goal = states[goal_index].clone()
            actual = states[PUSHT_QUERY + 1:end + 1][None].clone()
            available = torch.ones(actual.shape[:2], dtype=torch.bool)
            yield split, _row(source, "standard_logged", 0, goal_index, goal,
                              states[:PUSHT_QUERY + 1].clone(), actions[:PUSHT_QUERY].clone(),
                              actions[None, PUSHT_QUERY:end].clone(), actual, available,
                              cost=path_cost(euclidean_values(actual, goal)),
                              factual_index=0)


def _pusht_paired_rows(host, path, source_ids, gains, *, directional):
    with np.load(path, allow_pickle=False) as data:
        ids = data["source_ids"]
        images, goals, commands = data["rgb"], data["goal_rgb"], data["commands"]
        valid = data["valid" if directional else "frame_valid"]
        replay_match = None if directional else data["replay_match"]
        for i, source in enumerate(ids):
            if int(source) not in source_ids:
                continue
            goal = host.encode_rgb(goals[i:i + 1])[0].cpu()
            for j, gain in enumerate(gains):
                if replay_match is not None and not bool(replay_match[i, j]):
                    raise ValueError(f"PushT source {source} does not restore a common root")
                rgb, frame_valid = images[i, j], valid[i, j]
                raw_commands = commands[i] if directional else commands[i, j]
                np.testing.assert_array_equal(rgb[0, :PUSHT_QUERY + 1], rgb[1, :PUSHT_QUERY + 1])
                np.testing.assert_array_equal(raw_commands[0, :PUSHT_QUERY],
                                              raw_commands[1, :PUSHT_QUERY])
                if not frame_valid[:, :PUSHT_QUERY + 2].all():
                    raise ValueError(f"PushT source {source} lacks an observed first candidate block")
                prefix = host.encode_rgb(rgb[0, :PUSHT_QUERY + 1]).cpu()
                tail = rgb[:, PUSHT_QUERY + 1:]
                available = frame_valid[:, PUSHT_QUERY + 1:].copy()
                actual = prefix.new_zeros((*tail.shape[:2], prefix.shape[-1]))
                actual[torch.from_numpy(available)] = host.encode_rgb(tail[available]).cpu()
                actions = host.pack_actions(raw_commands).cpu()
                cost = path_cost(euclidean_values(actual, goal)) if available.all() else None
                yield _row(source, gain, 0, source, goal, prefix, actions[0, :PUSHT_QUERY],
                           actions[:, PUSHT_QUERY:], actual, torch.from_numpy(available), cost=cost)


def _pusht_data(device):
    host = _native_module("gile_lewm").make_host("pusht", device)
    directional = PRESSURE / "pusht/DIRECTIONAL_EXECUTION_BRANCHES.npz"
    persistent = RESULTS / "stage0_persistent/pusht/pusht_branches.npz"
    standard = RESULTS / "subconscious_20261208/data/pusht.pt"
    with np.load(directional, allow_pickle=False) as dev, np.load(persistent, allow_pickle=False) as fit:
        dev_ids = set(map(int, dev["source_ids"]))
        fit_ids = set(map(int, fit["source_ids"])) - dev_ids
    if not fit_ids or not dev_ids:
        raise ValueError("Expected independent PushT paired fit and development sources")
    rows = {"fit": [], "dev": []}
    for split, record in _pusht_logged_rows(standard):
        if record["source"] in fit_ids or record["source"] in dev_ids:
            raise ValueError("PushT logged source overlaps the reserved paired panels")
        rows[split].append(record)
    rows["fit"].extend(_pusht_paired_rows(host, persistent, fit_ids, ((1., 1.), (.8, .8)),
                                          directional=False))
    rows["dev"].extend(_pusht_paired_rows(host, directional, dev_ids, ((1., 1.), (.8, 1.), (1., .8)),
                                          directional=True))
    return rows, dict(history_size=host.history_length,
                      assets=[str(path.relative_to(ROOT)) for path in (standard, persistent, directional)])


def _ant_encode(host, pixels, proprio):
    visual_shape = pixels.shape[:-3]
    pixels = pixels.reshape(-1, *pixels.shape[-3:])
    proprio = proprio.reshape(-1, proprio.shape[-1])
    frames = []
    for start in range(0, len(pixels), BATCH_FRAMES):
        end = start + BATCH_FRAMES
        encoded, _ = host.encode_rgb(pixels[start:end], proprio[start:end])
        frames.append(encoded.cpu())
    return torch.cat(frames).reshape(*visual_shape, -1)


def _ant_rows(host, folder, goals_file):
    import h5py

    directory = ANT_ARCHIVE / folder
    panel = directory / "crossed_raw50"
    protocol = json.loads((panel / "protocol.json").read_text(encoding="utf-8"))
    histories, candidates, goals = (protocol[key] for key in ("histories", "candidates", "goals"))
    if histories != candidates or set(goals) != set(protocol["source_episodes"]):
        raise ValueError("The Ant protocol requires a real diagonal and split-local goals")
    query, deadline = (protocol[key] for key in ("query_raw", "deadline_raw"))
    start, stop = query // STRIDE, deadline // STRIDE
    goal_vectors = {
        goal: host.encode_visual_goal(goals_file[f"episodes/{goal}/goal_rgb"][:][None])[0].cpu()
        for goal in goals
    }
    with (h5py.File(directory / "public.h5", "r") as public,
          h5py.File(panel / "raw55_observations.h5", "r") as first,
          h5py.File(panel / "labels.h5", "r") as labels):
        if not all(bool(file.attrs["complete"]) for file in (public, first, labels)):
            raise ValueError("The Ant physical and truth archives must be complete")
        if int(first.attrs["observation_raw"]) != query + STRIDE or query % STRIDE or deadline % STRIDE:
            raise ValueError("Ant endpoint timing does not match the native action block")
        np.testing.assert_array_equal(first["histories"][:], histories)
        np.testing.assert_array_equal(first["candidates"][:], candidates)
        np.testing.assert_array_equal(labels["goal_source_episodes"][:], goals)
        for source in protocol["source_episodes"]:
            key = f"episodes/{source}"
            tracks = [public[key][str(history)] for history in histories]
            for track in tracks:
                np.testing.assert_array_equal(track["raw_indices"][:stop + 1],
                                              np.arange(0, deadline + 1, STRIDE))
            rgb = np.stack([track["pixels"][:stop + 1] for track in tracks])
            proprio = np.stack([track["proprio"][:stop + 1] for track in tracks])
            logged = _ant_encode(host, rgb, proprio)
            raw = np.stack([track["actions"][:stop] for track in tracks])
            packed = host.pack_actions(raw.reshape(len(tracks), stop * STRIDE, 8)).cpu()
            rgb_first, body_first = first[key]["pixels"][:], first[key]["proprio"][:]
            diagonal = np.arange(len(histories))
            np.testing.assert_array_equal(rgb_first[diagonal, diagonal], rgb[:, start + 1])
            np.testing.assert_array_equal(body_first[diagonal, diagonal], proprio[:, start + 1])
            endpoints = _ant_encode(host, rgb_first, body_first)
            observed = labels[key]["future_success"][:]
            settled = labels[key]["settled"][:]
            candidate_actions = packed[:, start:].contiguous()
            for h, history in enumerate(histories):
                prefix = logged[h, :start + 1].clone()
                received = packed[h, :start].clone()
                actual = logged.new_zeros((len(candidates), stop - start, logged.shape[-1]))
                valid = torch.zeros(actual.shape[:2], dtype=torch.bool)
                actual[:, 0] = endpoints[h]
                actual[h, 1:] = logged[h, start + 2:]
                valid[:, 0] = True
                valid[h, 1:] = True
                for j, goal_id in enumerate(goals):
                    yield _row(source, "crossed_raw50", history, goal_id, goal_vectors[goal_id],
                               prefix, received, candidate_actions,
                               actual, valid, hit=torch.from_numpy(observed[h, :, j].copy()),
                               settled=settled[h, j], factual_index=h)


def _ant_data(device):
    import h5py

    sys.path.insert(0, str(ANT_RUNTIME))
    from ant_host import AntHost

    host = AntHost(device)
    if not isinstance(host.model.encoder.projector, torch.nn.Identity):
        raise ValueError("Published Ant visual goal must occupy the first 256 fused coordinates")
    with h5py.File(ANT_ARCHIVE / "goal_activity_learning.h5", "r") as goals_file:
        folders = {"fit": "activity_support", "dev": "activity_support_development"}
        rows = {split: list(_ant_rows(host, folder, goals_file)) for split, folder in folders.items()}
    return rows, dict(history_size=1, assets=[str((ANT_ARCHIVE / folder).relative_to(ROOT))
                                               for folder in folders.values()])


def _validate(packet):
    sources = {}
    history_size = packet["meta"]["history_size"]
    for split in ("fit", "dev"):
        rows = packet[split]
        sources[split] = sorted({row["source"] for row in rows})
        if not rows:
            raise ValueError(f"The {split} split has no real sources")
        for row in rows:
            prefix, received = row["history_latents"], row["history_actions"]
            actions = row["candidate_actions"]
            first, later, mask = row["actual_first"], row["actual_later"], row["actual_later_mask"]
            size, horizon, control = actions.shape
            dimension = prefix.shape[-1]
            goal = row["goal"]
            factual = row["candidate_factual_index"]
            if (prefix.ndim != 2 or len(prefix) <= history_size
                    or received.shape != (len(prefix) - 1, control) or first.shape != (size, dimension)
                    or later.shape != (size, horizon - 1, dimension) or mask.shape != later.shape[:2]
                    or mask.dtype != torch.bool or goal.ndim != 1 or goal.numel() > dimension
                    or (factual is not None and not 0 <= factual < size)):
                raise ValueError(f"Inconsistent native tensor alignment at source {row['source']}")
            for target in ("goal_cost", "goal_hit"):
                value = row[target]
                if value is not None and value.shape != (size,):
                    raise ValueError(f"Inconsistent {target} at source {row['source']}")
    if set(sources["fit"]) & set(sources["dev"]):
        raise ValueError("A physical source crosses the fit/development boundary")
    if packet["task"] == "ant":
        for split in ("fit", "dev"):
            if not {row["goal_id"] for row in packet[split]} <= set(sources[split]):
                raise ValueError("An Ant goal crosses the fit/development boundary")
    return sources


@torch.no_grad()
def prepare_revision_data(task, path, device="cpu"):
    """Encode the verified archives into one CPU packet without environment calls."""
    if task == "pusht":
        rows, metadata = _pusht_data(device)
    elif task == "ant":
        rows, metadata = _ant_data(device)
    else:
        raise ValueError("Expected the PushT or AntMaze source protocol")
    packet = dict(task=task, meta=metadata, **rows)
    metadata["sources"] = _validate(packet)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        torch.save(packet, output)
    return packet


def load_revision_data(path):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if packet["meta"]["sources"] != _validate(packet):
        raise ValueError("The saved source manifest differs from its rows")
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("pusht", "ant"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75)
    packet = prepare_revision_data(args.task, args.path, args.device)
    samples = {split: len(packet[split]) for split in ("fit", "dev")}
    print(json.dumps(dict(task=args.task, samples=samples, meta=packet["meta"]), indent=2))


if __name__ == "__main__":
    main()
