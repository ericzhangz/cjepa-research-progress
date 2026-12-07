"""Stage 0 PushT development branches, with model-visible and evaluator data split."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tarfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/prbd_current_frame_read_20261124"
ARCHIVE = SOURCE / "official_pusht_train_shard_00.tar"
NATIVE_EVAL = (
    ROOT / "runs/prbd_lewm_tension_20261130/activity_jepa_convex_pusht_20261205/pusht_mini"
)
GAINS = (1.0, 0.8)
SEED = 0
ROOTS = 16
BLOCK_SIZE = 5
RESOLUTION = 224
TOTAL_BLOCKS = 8
PREFIX_RAW = 4 * BLOCK_SIZE
TOTAL_RAW = TOTAL_BLOCKS * BLOCK_SIZE


def prepare_sources(output: Path) -> None:
    """Read initial/goal poses and commands in the base Python data environment."""
    sys.path.insert(0, str(SOURCE))
    from read_official_pusht_history import read_rows

    if output.exists():
        raise FileExistsError(output)
    with tarfile.open(ARCHIVE, "r:") as archive:
        index = {member.name: member for member in archive.getmembers()}
        field = "meta/episode_ends"
        metadata = json.load(archive.extractfile(index[f"shard_00.zarr/{field}/.zarray"]))
        ends, _ = read_rows(archive, index, field, np.arange(metadata["shape"][0]))
        starts = np.r_[0, ends[:-1]]
        eligible = np.flatnonzero(ends - starts >= TOTAL_RAW + 1)
        if len(eligible) < ROOTS:
            raise ValueError("Not enough length-eligible local development sources")
        source_ids = np.sort(np.random.default_rng(SEED).choice(eligible, ROOTS, replace=False))
        rows = starts[source_ids, None] + np.arange(TOTAL_RAW + 1)
        states, _ = read_rows(archive, index, "data/state", rows.ravel())
        action_rows = rows[:, :TOTAL_RAW]
        actions, _ = read_rows(archive, index, "data/action", action_rows.ravel())
    states = states.reshape(ROOTS, TOTAL_RAW + 1, 5).astype(np.float64)
    actions = actions.reshape(ROOTS, TOTAL_RAW, 2).astype(np.float32)
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite logged source state or action")
    if len(np.unique(states[:, 0], axis=0)) != ROOTS:
        raise ValueError("Selected source roots are not distinct")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, source_ids=source_ids, episode_starts=starts[source_ids],
                            states=states, absolute_commands=actions)
    print("PushT development source IDs:", source_ids.tolist(), flush=True)


def physical_state(env) -> np.ndarray:
    """Read enough simulator state to verify deterministic paired replay."""
    return np.r_[env._get_obs(), np.asarray(env.block.velocity), env.block.angular_velocity,
                 env.n_contact_points]


def capture_branch(PushT, initial, goal, raw_commands, gain, gain_stop=PREFIX_RAW):
    """A new seeded simulator deterministically executes the common prefix then one candidate."""
    env = PushT(resolution=RESOLUTION, relative=True, render_mode="rgb_array")
    try:
        _, info = env.reset(seed=SEED, options=dict(variation=[], state=initial, goal_state=goal))
        if env.action_scale != 100:
            raise ValueError("Logged absolute-to-relative conversion expects native scale 100")
        frames = np.zeros((TOTAL_BLOCKS + 1, RESOLUTION, RESOLUTION, 3), dtype=np.uint8)
        frame_valid = np.zeros(TOTAL_BLOCKS + 1, dtype=np.bool_)
        applied = np.full((TOTAL_RAW, 2), np.nan, dtype=np.float32)
        physical_trace = np.full((TOTAL_RAW + 1, len(physical_state(env))), np.nan)
        success = np.zeros(TOTAL_RAW + 1, dtype=np.bool_)
        frames[0], frame_valid[0] = np.asarray(env.render()), True
        physical_trace[0] = physical_state(env)
        success[0] = env.eval_state(goal, env._get_obs())[0]
        raw_steps = 0
        terminated = bool(success[0])
        truncated = False
        for index, command in enumerate(raw_commands):
            if terminated or truncated:
                break
            gain_active = 2 * BLOCK_SIZE <= index < gain_stop
            applied[index] = np.clip(command * (gain if gain_active else 1.0),
                                     env.action_space.low, env.action_space.high)
            _, _, terminated, truncated, _ = env.step(applied[index])
            raw_steps = index + 1
            physical_trace[raw_steps] = physical_state(env)
            success[raw_steps] = env.eval_state(goal, env._get_obs())[0]
            if raw_steps % BLOCK_SIZE == 0:
                frames[raw_steps // BLOCK_SIZE] = np.asarray(env.render())
                frame_valid[raw_steps // BLOCK_SIZE] = True
        return (frames, frame_valid, applied, physical_trace, success, raw_steps,
                np.asarray(info["goal"], dtype=np.uint8).copy(), terminated, truncated)
    finally:
        env.close()


def capture(sources: Path, output: Path, persistent_gain: bool = False) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(NATIVE_EVAL))
    from run_evaluation import load_environment_class

    PushT = load_environment_class()
    private_path = output.with_name(output.stem + "_evaluator.npz")
    manifest_path = output.with_suffix(".json")
    if any(path.exists() for path in (output, private_path, manifest_path)):
        raise FileExistsError("Refusing to overwrite Stage 0 PushT artifacts")
    with np.load(sources, allow_pickle=False) as data:
        states, absolute = data["states"], data["absolute_commands"]
        source_ids, starts = data["source_ids"], data["episode_starts"]
    fixed = np.clip((absolute - states[:, :-1, :2]) / 100, -1, 1).astype(np.float32)
    candidate_commands = np.repeat(fixed[:, None], 2, axis=1)
    if persistent_gain:
        candidate_commands[:, 0, PREFIX_RAW:] = np.clip(0.6 * fixed[:, PREFIX_RAW:], -1, 1)
        candidate_commands[:, 1, PREFIX_RAW:] = np.clip(1.3 * fixed[:, PREFIX_RAW:], -1, 1)
        candidates = ("Both scale the same source raw20–39 reference, 0.6x and 1.3x, "
                      "and clip to native relative bounds before applying either condition.")
        gain_stop = TOTAL_RAW
    else:
        candidate_commands[:, 1, PREFIX_RAW:PREFIX_RAW + BLOCK_SIZE] *= -1
        candidates = "Both use source raw20–39. Candidate one reverses raw20–24 only."
        gain_stop = PREFIX_RAW
    frozen_commands = np.repeat(candidate_commands[:, None], 2, axis=1)
    frozen_commands = frozen_commands.reshape(ROOTS, 2, 2, TOTAL_BLOCKS, BLOCK_SIZE, 2)
    dims = (ROOTS, 2, 2)
    rgb = np.zeros((*dims, TOTAL_BLOCKS + 1, RESOLUTION, RESOLUTION, 3), dtype=np.uint8)
    goal_rgb = np.empty((ROOTS, RESOLUTION, RESOLUTION, 3), dtype=np.uint8)
    frame_valid = np.zeros((*dims, TOTAL_BLOCKS + 1), dtype=np.bool_)
    steps = np.zeros(dims, dtype=np.int64)
    applied = np.full(frozen_commands.shape, np.nan, dtype=np.float32)
    truth = np.full((*dims, TOTAL_RAW + 1, 11), np.nan)
    success = np.zeros((*dims, TOTAL_RAW + 1), dtype=np.bool_)
    replay_match = np.empty((ROOTS, 2), dtype=np.bool_)
    burn_in_match = np.empty(ROOTS, dtype=np.bool_)
    terminated = np.empty(dims, dtype=np.bool_)
    truncated = np.empty(dims, dtype=np.bool_)
    start = time.perf_counter()
    for index in range(ROOTS):
        initial = np.r_[states[index, 0], 0.0, 0.0]
        goal = np.r_[states[index, TOTAL_RAW], 0.0, 0.0]
        for condition, gain in enumerate(GAINS):
            for branch in range(2):
                result = capture_branch(PushT, initial, goal, candidate_commands[index, branch],
                                        gain, gain_stop)
                case = (index, condition, branch)
                rgb[case], frame_valid[case] = result[0], result[1]
                applied[case] = result[2].reshape(TOTAL_BLOCKS, BLOCK_SIZE, 2)
                truth[case], success[case], steps[case] = result[3:6]
                if condition == 0 and branch == 0:
                    goal_rgb[index] = result[6]
                elif not np.array_equal(goal_rgb[index], result[6]):
                    raise ValueError(f"Goal rendering changed across paired branches for root {index}")
                terminated[case], truncated[case] = result[7:]
            replay_match[index, condition] = (
                int(steps[index, condition].min()) >= PREFIX_RAW
                and np.array_equal(truth[index, condition, 0, :PREFIX_RAW + 1],
                                   truth[index, condition, 1, :PREFIX_RAW + 1])
                and np.array_equal(rgb[index, condition, 0, :5], rgb[index, condition, 1, :5])
            )
        burn_in_match[index] = (
            int(steps[index].min()) >= 2 * BLOCK_SIZE
            and np.array_equal(truth[index, 0, 0, :2 * BLOCK_SIZE + 1],
                               truth[index, 1, 0, :2 * BLOCK_SIZE + 1])
            and np.array_equal(rgb[index, 0, 0, :3], rgb[index, 1, 0, :3])
        )
        print(f"PushT {index + 1}/{ROOTS}: source {source_ids[index]}, "
              f"replay {replay_match[index].tolist()}, raw steps {steps[index].tolist()}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, rgb=rgb, commands=frozen_commands, frame_valid=frame_valid,
                            step_count=steps, goal_rgb=goal_rgb, replay_match=replay_match,
                            source_ids=source_ids)
    with private_path.open("xb") as stream:
        np.savez_compressed(stream, applied=applied, physics=truth, success=success, step_count=steps,
                            replay_match=replay_match, burn_in_match=burn_in_match,
                            terminated=terminated, truncated=truncated, source_ids=source_ids,
                            source_initial=states[:, 0], source_goal=states[:, TOTAL_RAW],
                            source_episode_starts=starts)
    manifest = dict(
        reference_source=str(ARCHIVE), source_ids=source_ids.tolist(),
        source_selection="Seed 0, without replacement from episodes at least 41 frames, outcome-blind.",
        source_scope="PhysiCalWorld training-source development; dynamics are native nominal PushT.",
        environment="Existing stable-worldmodel PushT under camera's pygame and explicit Pymunk7 overlay.",
        goal="Recorded raw40 pose rendered before either candidate by seeded reset's native goal renderer.",
        raw_command="Clip((logged absolute command - logged pusher xy) / 100) to native relative bounds.",
        candidates=candidates,
        conditions=list(GAINS), gain_start=2 * BLOCK_SIZE, gain_stop=gain_stop,
        replay="Seeded re-simulation checks bitwise physical observations, velocity/contact trace and RGB.",
        full_replay_pairs=int(replay_match.sum()), scheduled_replay_pairs=ROOTS * 2,
        burn_in_cross_condition_matches=int(burn_in_match.sum()),
        full_continuation_pairs=int((steps.min(axis=-1) == TOTAL_RAW).sum()),
        early_stop="Native termination retains actual prefix; invalid remaining frames are explicitly masked.",
        training=False, elapsed_seconds=time.perf_counter() - start,
    )
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    source_parser = subparsers.add_parser("prepare-sources")
    source_parser.add_argument("pack", type=Path)
    capture_parser = subparsers.add_parser("capture")
    capture_parser.add_argument("pack", type=Path)
    capture_parser.add_argument("output", type=Path)
    capture_parser.add_argument("--persistent-gain", action="store_true",
                                help="Apply gain through H4 and lock 0.6x/1.3x source-action candidates.")
    args = parser.parse_args()
    if args.mode == "prepare-sources":
        prepare_sources(args.pack)
    else:
        capture(args.pack, args.output, args.persistent_gain)


if __name__ == "__main__":
    main()
