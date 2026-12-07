"""Stage 0 development collection from the unmodified LeWM TwoRoom simulator."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "general_jepa/results/stage0_tworoom"
PERSISTENT_OUTPUT = ROOT / "general_jepa/results/stage0_persistent/tworoom"
GAINS = (1.0, 0.8)
CANDIDATE_SCALES = (0.6, 1.3)
ROOTS = 16
PRIMITIVES = 5
WARMUP_BLOCKS = 2
PREFIX_BLOCKS = 4
BRANCH_BLOCKS = 4
BLOCKS = PREFIX_BLOCKS + BRANCH_BLOCKS
SEED_START = 2026111900


def plan(source_episodes):
    """Select all commands by source ordinal before any simulator result."""
    if len(source_episodes) < 3 * ROOTS:
        raise ValueError("Need sixteen development sources and thirty-two disjoint donors")
    source_ids = np.asarray([row[0] for row in source_episodes[:ROOTS]], dtype=np.int64)
    donor_ids = np.empty((ROOTS, 2), dtype=np.int64)
    prefixes = np.empty((ROOTS, PREFIX_BLOCKS, PRIMITIVES, 2), dtype=np.float32)
    candidates = np.empty((ROOTS, 2, BRANCH_BLOCKS, PRIMITIVES, 2), dtype=np.float32)
    for root in range(ROOTS):
        prefixes[root] = source_episodes[root][3][:20].reshape(PREFIX_BLOCKS, PRIMITIVES, 2)
        for candidate in range(2):
            donor_id, _, _, actions = source_episodes[ROOTS + 2 * root + candidate]
            donor_ids[root, candidate] = donor_id
            candidates[root, candidate] = actions[20:40].reshape(BRANCH_BLOCKS, PRIMITIVES, 2)
    if len(np.unique(np.r_[source_ids, donor_ids.ravel()])) != 3 * ROOTS:
        raise ValueError("Each development or donor source must be distinct")
    if np.any(np.all(candidates[:, 0] == candidates[:, 1], axis=(1, 2, 3))):
        raise ValueError("Locked candidate branches must have distinct command tapes")
    if not np.isfinite(prefixes).all() or not np.isfinite(candidates).all():
        raise ValueError("The released command ranges must be complete and finite")
    return source_ids, donor_ids, prefixes, candidates


def collect_branch(env_class, seed, commands, gain, gain_end=PREFIX_BLOCKS):
    env = env_class(render_mode="rgb_array", render_target=False)
    try:
        obs, info = env.reset(
            seed=seed, options={"variation_values": {
                "agent.speed": np.array([5.0], dtype=np.float32)
            }},
        )
        first_frame = env.render()
        shape = first_frame.shape
        rgb = np.zeros((BLOCKS + 1, *shape), dtype=np.uint8)
        valid_frame = np.zeros(BLOCKS + 1, dtype=bool)
        used = np.zeros((BLOCKS, PRIMITIVES), dtype=bool)
        rgb[0], valid_frame[0] = first_frame, True
        goal_img = env._target_img.detach().cpu().numpy().transpose(1, 2, 0).copy()
        goal_state = np.asarray(info["goal_state"]).copy()
        state = np.full((BLOCKS * PRIMITIVES + 1, len(obs)), np.nan, dtype=np.float32)
        state[0] = np.asarray(obs)
        effective = commands.copy()
        effective[WARMUP_BLOCKS:gain_end] *= np.float32(gain)
        effective = np.clip(effective, env.action_space.low, env.action_space.high)
        positions = np.full((BLOCKS * PRIMITIVES + 1, 2), np.nan, dtype=np.float32)
        positions[0] = info["state"]
        counts = 0
        terminated = truncated = False
        for block in range(BLOCKS):
            for primitive in range(PRIMITIVES):
                obs, _, terminated, truncated, info = env.step(effective[block, primitive])
                counts += 1
                state[counts] = np.asarray(obs)
                positions[counts] = info["state"]
                used[block, primitive] = True
                if terminated or truncated:
                    break
            if all(used[block]):
                rgb[block + 1], valid_frame[block + 1] = env.render(), True
            if terminated or truncated:
                break
        return dict(
            rgb=rgb, frame_valid=valid_frame, goal=goal_img, commands=commands,
            applied=effective, executed=used, step_count=counts,
            full_state=state, positions=positions, goal_state=goal_state,
            terminated=bool(terminated), truncated=bool(truncated),
            final_distance=float(np.linalg.norm(positions[counts] - goal_state)),
        )
    finally:
        env.close()


def pack(results, key):
    shape = (ROOTS, len(GAINS), 2)
    batch = np.asarray([record[key] for record in results])
    return batch.reshape((*shape, *batch.shape[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--persistent", action="store_true",
        help="Use the existing roots with persistent gain and scaled reference branches")
    args = parser.parse_args()
    output = args.out or (PERSISTENT_OUTPUT if args.persistent else OUTPUT)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(ROOT))
    from research.p1a.prbd_tworoom_speed_data import TwoRoomEnv, ordinary_commands

    torch.set_num_threads(1)
    gain_end = BLOCKS if args.persistent else PREFIX_BLOCKS
    if args.persistent:
        previous = json.loads((OUTPUT / "PROTOCOL.json").read_text(encoding="utf-8"))
        source_ids = np.asarray(previous["sources"], dtype=np.int64)
        donor_ids = np.asarray(previous["candidate_donors"], dtype=np.int64)[:, :1]
        seed_start = previous["seed_start"]
        with np.load(OUTPUT / "LOCKED_COMMANDS.npz", allow_pickle=False) as locked:
            prefixes = locked["prefixes"]
            reference = locked["candidates"][:, 0]
        env = TwoRoomEnv(render_mode="rgb_array", render_target=False)
        try:
            candidates = np.stack([
                np.clip(reference * np.float32(scale), env.action_space.low, env.action_space.high)
                for scale in CANDIDATE_SCALES
            ], axis=1)
        finally:
            env.close()
        if np.any(np.all(candidates[:, 0] == candidates[:, 1], axis=(1, 2, 3))):
            raise ValueError("Both scaled candidates must differ for every locked root")
    else:
        source_ids, donor_ids, prefixes, candidates = plan(ordinary_commands())
        seed_start = SEED_START
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        source="official ordinary TwoRoom action tapes",
        roots="first half of previously declared TwoRoom nominal development calibration seeds",
        settings={"standard": GAINS[0], "action_attenuation": GAINS[1]},
        seed_start=seed_start,
        sources=source_ids.tolist(),
        candidate_donors=donor_ids.tolist(),
        prefix_raw_slice=[0, 20],
        candidate_raw_slice=[20, 40],
        gain_blocks_zero_based=list(range(WARMUP_BLOCKS, gain_end)),
        block_observation_clock=PRIMITIVES,
        goal="native rendered target position from reset seed at public start",
        termination="stop on native termination; only complete block-end observations valid",
        records_shape_order=["source", "gain", "candidate", "block_endpoint", "H", "W", "RGB"],
        visible_controls="commands; applied and truth only for evaluation audit",
    )
    if args.persistent:
        protocol.update(
            candidate_scales=CANDIDATE_SCALES,
            reference="candidate 0 from the previous Stage 0 locked command tapes",
            clipping="native action bounds on scaled public candidates and effective simulator controls",
        )
    (output / "PROTOCOL.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    np.savez_compressed(output / "LOCKED_COMMANDS.npz", prefixes=prefixes, candidates=candidates)
    started = time.perf_counter()
    rows = []
    for root, (prefix, choices) in enumerate(zip(prefixes, candidates)):
        for gain in GAINS:
            for candidate, suffix in enumerate(choices):
                commands = np.concatenate((prefix, suffix))
                branch = collect_branch(TwoRoomEnv, seed_start + root, commands, gain, gain_end)
                rows.append(branch)
                print(json.dumps(dict(root=int(source_ids[root]), gain=gain, candidate=candidate,
                    actual_primitives=branch["step_count"], terminal=branch["terminated"],
                    final_distance=branch["final_distance"])), flush=True)

    rgb, valid, goal = (pack(rows, key) for key in ("rgb", "frame_valid", "goal"))
    full_state, count = (pack(rows, key) for key in ("full_state", "step_count"))
    receipt_frames = slice(0, PREFIX_BLOCKS + 1)
    receipt_steps = slice(0, PREFIX_BLOCKS * PRIMITIVES + 1)
    same_rgb = np.all(rgb[:, :, 0, receipt_frames] == rgb[:, :, 1, receipt_frames], axis=(2, 3, 4, 5))
    same_state = np.all(
        full_state[:, :, 0, receipt_steps] == full_state[:, :, 1, receipt_steps], axis=(2, 3)
    )
    same_target = np.all(goal[:, :, 0] == goal[:, :, 1], axis=(2, 3, 4))
    complete_prefix = valid[:, :, :, receipt_frames].all(axis=(2, 3))
    matched = same_rgb & same_state & same_target & complete_prefix
    pre_gain_rgb = np.all(rgb[:, 0, :, :3] == rgb[:, 1, :, :3], axis=(1, 2, 3, 4, 5))
    pre_gain_state = np.all(full_state[:, 0, :, :11] == full_state[:, 1, :, :11], axis=(1, 2, 3))
    same_goals = np.all(goal == goal[:, :1, :1], axis=(1, 2, 3, 4, 5))
    matched &= (pre_gain_rgb & pre_gain_state & same_goals)[:, None]
    np.savez_compressed(output / "records.npz", rgb=rgb, frame_valid=valid,
        commands=pack(rows, "commands"), applied=pack(rows, "applied"), goal_rgb=goal[:, 0, 0],
        replay_match=matched, step_count=count, source_ids=source_ids)
    np.savez_compressed(output / "truth.npz", full_state=full_state, goal_state=pack(rows, "goal_state"),
        positions=pack(rows, "positions"), final_distance=pack(rows, "final_distance"),
        terminated=pack(rows, "terminated"), truncated=pack(rows, "truncated"),
        executed=pack(rows, "executed"), source_ids=source_ids)
    summary = dict(
        unique_development_sources=int(len(source_ids)), total_branches=len(rows),
        total_executed_primitives=int(count.sum()), complete_branches=valid[..., -1].sum(axis=(0, 2)).tolist(),
        paired_prefix_matches=matched.tolist(), matches_per_condition=matched.sum(axis=0).tolist(),
        same_rgb= same_rgb.tolist(), same_full_native_state= same_state.tolist(),
        complete_prefix=complete_prefix.tolist(), pre_gain_rgb=pre_gain_rgb.tolist(),
        pre_gain_state=pre_gain_state.tolist(), same_goals=same_goals.tolist(), seconds=time.perf_counter()-started,
    )
    (output / "REPLAY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
