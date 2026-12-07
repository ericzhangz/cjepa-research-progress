"""Collect the locked persistent Stage 0 protocol on official FourRoom tasks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

from general_jepa.stage0_tworoom import (
    BLOCKS, CANDIDATE_SCALES, GAINS, PREFIX_BLOCKS, PRIMITIVES, ROOTS,
    WARMUP_BLOCKS, pack,
)
from runs.prbd_fourroom_preflight_20261202.collect import (
    ASSET, CODE, advance, array, configuration, fact, image, json_file,
    load_pack, restore_task, rng_record,
)


OUTPUT = Path(__file__).resolve().parent / "results/stage0_persistent/fourroom"
TASK_IDS = np.arange(ROOTS)
PREFIX_RAW = PREFIX_BLOCKS * PRIMITIVES
WARMUP_RAW = WARMUP_BLOCKS * PRIMITIVES
TOTAL_RAW = BLOCKS * PRIMITIVES


def collect_branch(episode, kwargs, metadata, commands, gain):
    # The official setter aliases the initial NumPy archive slice in a Torch tensor.
    # Isolate it because stepping the distractors mutates their positions in place.
    task = dict(episode, distractor_xy=array(episode["distractor_xy"])[:1].copy())
    env, seed = restore_task(task, kwargs, metadata)
    try:
        effective = commands.copy()
        effective[WARMUP_BLOCKS:] *= np.float32(gain)
        effective = np.clip(effective, env.action_space.low, env.action_space.high)
        first_frame = image(env.render())
        rgb = np.zeros((BLOCKS + 1, *first_frame.shape), dtype=first_frame.dtype)
        valid = np.zeros(BLOCKS + 1, dtype=bool)
        rgb[0], valid[0] = first_frame, True
        position, distractors, distance = fact(env)
        positions = np.full((TOTAL_RAW + 1, *position.shape), np.nan, dtype=np.float32)
        moving = np.full((TOTAL_RAW + 1, *distractors.shape), np.nan, dtype=np.float32)
        distances = np.full(TOTAL_RAW + 1, np.nan)
        positions[0], moving[0], distances[0] = position, distractors, distance
        rng = {0: rng_record(env)}
        for step, command in enumerate(effective.reshape(TOTAL_RAW, 2), start=1):
            positions[step], moving[step], distances[step], terminated = advance(env, command)
            if step % PRIMITIVES == 0:
                rgb[step // PRIMITIVES], valid[step // PRIMITIVES] = image(env.render()), True
            if step in (WARMUP_RAW, PREFIX_RAW):
                rng[step] = rng_record(env)
            if terminated:
                break
        return dict(
            rgb=rgb, frame_valid=valid, applied=effective, step_count=step, seed=seed,
            positions=positions, distractors=moving, distances=distances, rng=rng,
            terminated=terminated,
        )
    finally:
        env.close()


def collect(task_pack, output):
    payload = load_pack(task_pack)
    config_path, kwargs = configuration(CODE)
    episodes = [payload["data"][task] for task in TASK_IDS]
    metadata = [payload["task_info"]["tasks"][task] for task in TASK_IDS]
    controls = np.stack([array(episode["action"])[:TOTAL_RAW] for episode in episodes])
    controls = controls.reshape(ROOTS, BLOCKS, PRIMITIVES, 2).astype(np.float32)
    goals = np.stack([image(episode["pixels"][-1]) for episode in episodes])
    template_env, _ = restore_task(episodes[0], kwargs, metadata[0])
    try:
        candidates = np.stack([
            np.clip(controls[:, PREFIX_BLOCKS:] * np.float32(scale),
                    template_env.action_space.low, template_env.action_space.high)
            for scale in CANDIDATE_SCALES
        ], axis=1)
    finally:
        template_env.close()
    if np.any(np.all(candidates[:, 0] == candidates[:, 1], axis=(1, 2, 3))):
        raise ValueError("Scaled candidate commands must differ at every locked root")
    prefixes = controls[:, :PREFIX_BLOCKS]
    commands = np.concatenate((np.repeat(prefixes[:, None], 2, axis=1), candidates), axis=2)
    commands = np.repeat(commands[:, None], len(GAINS), axis=1)
    output.mkdir(parents=True, exist_ok=False)
    json_file(output / "PROTOCOL.json", dict(
        task_pack=str(task_pack), config=str(config_path), source_ids=TASK_IDS.tolist(),
        source_scope="first sixteen ordinal official tasks, used here as a development panel",
        seeds=[int(row["seed"]) for row in metadata],
        reference="released expert commands raw20:40 of the same source task", goal="published raw75 RGB",
        prefix_raw_slice=[0, PREFIX_RAW], candidate_raw_slice=[PREFIX_RAW, TOTAL_RAW],
        gains=list(GAINS), effective_gain_raw_slice=[WARMUP_RAW, TOTAL_RAW],
        candidate_scales=list(CANDIDATE_SCALES), stride=PRIMITIVES, training=False,
        clipping="native action-space low/high before and after hidden execution gain",
        restoration="official seed and layout, copy initial distractor coordinates per branch to prevent archive aliasing",
        termination="stop on official success, retain only complete block-end observations",
        runtime_kwargs=kwargs,
    ))
    np.savez_compressed(output / "LOCKED_COMMANDS.npz", prefixes=prefixes, candidates=candidates)

    started = time.perf_counter()
    rows = [collect_branch(episode, kwargs, meta, commands[index, condition, candidate], gain)
            for index, (episode, meta) in enumerate(zip(episodes, metadata, strict=True))
            for condition, gain in enumerate(GAINS) for candidate in range(2)]
    rgb, valid, count = (pack(rows, key) for key in ("rgb", "frame_valid", "step_count"))
    positions, distractors, distances = (pack(rows, key) for key in ("positions", "distractors", "distances"))
    rng = np.asarray([row["rng"] for row in rows], dtype=object).reshape(ROOTS, len(GAINS), 2)
    receipt = slice(0, PREFIX_BLOCKS + 1)
    steps = slice(0, PREFIX_RAW + 1)
    same_rgb = (rgb[:, :, 0, receipt] == rgb[:, :, 1, receipt]).all(axis=(2, 3, 4, 5))
    same_position = (positions[:, :, 0, steps] == positions[:, :, 1, steps]).all(axis=(2, 3))
    # NaNs from unused distractor slots are part of the released environment representation.
    same_distractors = np.isclose(distractors[:, :, 0, steps], distractors[:, :, 1, steps],
                                  rtol=0, atol=0, equal_nan=True).all(axis=(2, 3, 4))
    same_rng = np.asarray([[left == right and PREFIX_RAW in left for left, right in case] for case in rng])
    complete_prefix = valid[..., receipt].all(axis=(2, 3))

    warm_frames = slice(0, WARMUP_BLOCKS + 1)
    warm_steps = slice(0, WARMUP_RAW + 1)
    warm_rgb = (rgb[:, 0, :, warm_frames] == rgb[:, 1, :, warm_frames]).all(axis=(1, 2, 3, 4, 5))
    warm_position = (positions[:, 0, :, warm_steps] == positions[:, 1, :, warm_steps]).all(axis=(1, 2, 3))
    warm_distractors = np.isclose(distractors[:, 0, :, warm_steps], distractors[:, 1, :, warm_steps],
                                  rtol=0, atol=0, equal_nan=True).all(axis=(1, 2, 3, 4))
    warm_rng = np.asarray([all(case[0, candidate].get(WARMUP_RAW) is not None
                               and case[0, candidate][WARMUP_RAW] == case[1, candidate].get(WARMUP_RAW)
                               for candidate in range(2)) for case in rng])
    warm_match = warm_rgb & warm_position & warm_distractors & warm_rng
    matched = complete_prefix & same_rgb & same_position & same_distractors & same_rng & warm_match[:, None]
    published = np.stack([array(episode["state"])[:PREFIX_RAW + 1] for episode in episodes])
    published_ego_error = float(np.max(np.abs(positions[:, 0, 0, steps] - published)))
    if not np.isfinite(published_ego_error) or published_ego_error > 1e-4:
        raise RuntimeError("Nominal prefix does not reproduce published ego states")

    np.savez_compressed(output / "records.npz", source_ids=TASK_IDS, rgb=rgb,
                        frame_valid=valid, commands=commands, goal_rgb=goals, replay_match=matched,
                        step_count=count)
    np.savez_compressed(output / "truth.npz", source_ids=TASK_IDS, positions=positions,
                        distractors=distractors, distances=distances, applied=pack(rows, "applied"),
                        terminated=pack(rows, "terminated"), step_count=count)
    summary = dict(
        unique_development_sources=ROOTS, total_branches=len(rows), total_executed_primitives=int(count.sum()),
        complete_branches=valid[..., -1].sum(axis=(0, 2)).tolist(),
        matches_per_condition=matched.sum(axis=0).tolist(), paired_prefix_matches=matched.tolist(),
        same_rgb=same_rgb.tolist(), same_position=same_position.tolist(),
        same_distractors=same_distractors.tolist(), same_rng=same_rng.tolist(),
        complete_prefix=complete_prefix.tolist(), warm_match=warm_match.tolist(),
        nominal_prefix_published_ego_max_error=published_ego_error, seconds=time.perf_counter() - started,
    )
    json_file(output / "REPLAY.json", summary)
    print(f"FourRoom branches={len(rows)}, exact matches={summary['matches_per_condition']}, "
          f"complete branches={summary['complete_branches']}, elapsed={summary['seconds']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-pack", type=Path, default=ASSET)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    sys.path[:0] = [str(CODE / "h_jepa"), str(CODE)]
    torch.set_num_threads(2)
    collect(args.task_pack, args.out)


if __name__ == "__main__":
    main()
