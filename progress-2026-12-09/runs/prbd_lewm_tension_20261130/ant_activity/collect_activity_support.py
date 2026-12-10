"""Collect actual same-task Ant continuations to the original 350-control deadline."""
import argparse
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np

from directional_ant_teacher import DirectionalAntTeacher, feedback_action
from replay_candidate import integration_state


HERE = Path(__file__).resolve().parent / "original_goal_data"
SOURCE = HERE / "goal_activity_learning.h5"
OUTPUT = HERE / "activity_support"
EPISODES = tuple(range(1559, 1571))
DEVELOPMENT = tuple(range(1571, 1575))
REPEATS = 8
BUDGET, PREFIX, BLOCK, STRIDE = 350, 25, 25, 5
SEED = 42
RECEIPTS = np.arange(0, BUDGET + 1, STRIDE)
PUBLIC = {"goal_rgb", "pixels", "proprio", "actions", "raw_indices"}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def assigned_streams(episode, repeat):
    direction, noise = np.random.SeedSequence([SEED, episode, repeat]).spawn(2)
    turns = np.random.default_rng(direction).choice((-1, 0, 1), (BUDGET - PREFIX) // BLOCK)
    return turns.tolist(), np.random.default_rng(noise)


def observe(env):
    before = integration_state(env)
    image = env.get_ob(ob_type="pixels").copy()
    body = env.get_ob(ob_type="states")[2:].astype(np.float32)
    np.testing.assert_array_equal(integration_state(env), before)
    if image.shape != (64, 64, 3) or image.dtype != np.uint8 or body.shape != (27,):
        raise ValueError("Expected the published textured Ant RGB and body observation")
    return image, body


def execute(env, action, goal):
    _, _, terminated, truncated, info = env.step(action)
    xy = np.asarray(env.get_xy()).copy()
    expected = np.linalg.norm(xy - goal) <= 1.
    success = bool(info["success"])
    if terminated or truncated or not np.isfinite(xy).all() or success != expected:
        raise RuntimeError("The Ant step violated the recorded post-control success contract")
    return xy, success


def shared_prefix(env, record, goal):
    import mujoco

    mujoco.mj_resetData(env.model, env.data)
    env.set_state(record["qpos"][0], record["qvel"][0])
    env.cur_goal_xy = goal.copy()
    first = observe(env)
    observations = [first]
    positions = [np.asarray(env.get_xy()).copy()]
    events = [bool(env.compute_success())]
    controls = record["raw_actions"][:PREFIX]
    for raw, action in enumerate(controls, 1):
        xy, success = execute(env, action, goal)
        positions.append(xy)
        events.append(success)
        if raw % STRIDE == 0:
            observations.append(observe(env))
    np.testing.assert_array_equal(events[1:], record["raw_success"][1:PREFIX+1].reshape(-1).astype(bool))
    error = float(np.linalg.norm(np.asarray(positions) - record["raw_xy"][:PREFIX+1], axis=-1).max())
    pixels, body = zip(*observations)
    rgb_mae = np.abs(np.asarray(pixels, dtype=np.float64) - record["pixels"][:len(pixels)]).mean((1, 2, 3))
    if error > .05 or rgb_mae.max() > 1:
        raise ValueError(f"The common actual prefix failed source replay: xy={error}, RGB={rgb_mae.max()}")
    return integration_state(env), controls, observations, positions, events, error, float(rgb_mae.max())


def collect(teacher_python, *, output=OUTPUT, episodes=EPISODES):
    if not teacher_python.is_file():
        raise FileNotFoundError(teacher_python)
    output.mkdir()
    schedules = {str(episode): {str(i): assigned_streams(episode, i)[0] for i in range(REPEATS)}
                 for episode in episodes}
    write_json(output / "protocol.json", dict(
        source=str(SOURCE), fit_source_episodes=episodes, repeats=REPEATS, budget_raw=BUDGET,
        split="development" if episodes == DEVELOPMENT else "fit",
        common_actual_prefix_raw=PREFIX, direction_block_raw=BLOCK, receipt_stride_raw=STRIDE,
        schedule=schedules, seed_entropy="[42, source episode, repeat], two spawned independent streams",
        branch_policy="published direction actor; equiprobable -90/0/+90° toward the current oracle subgoal; "
                      "recompute direction every control, clip standard 0.2 noise as in the published collector",
        goal="own original goal image, coordinates used only by collector and success audit",
        end_label="any actual post-control success in raw1..350; raw0 excluded",
        after_success="record actual diagnostic continuation to 350 with the same policy",
        renderer="textured Ant medium, back camera 64x64, fixed GLFW context",
        prefix_fidelity="max XY error <= 0.05 m, all decoded prefix RGB frames <= 1 MAE; "
                        "every post-control source success agrees",
        all_assignments_retained=True, teacher_python=str(teacher_python)))

    os.environ["MUJOCO_GL"] = "glfw"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import mujoco
    from ogbench.locomaze.maze import make_maze_env

    began = time.perf_counter()
    env = make_maze_env("ant", "maze", maze_type="medium", ob_type="pixels",
                        render_mode=None, width=64, height=64, camera_name="back", terminate_at_goal=False)
    env._ob_type, env._goal_tol = "states", 1.
    state_kind = mujoco.mjtState.mjSTATE_INTEGRATION
    try:
        with (DirectionalAntTeacher(teacher_python) as teacher, h5py.File(SOURCE, "r") as source,
              h5py.File(output / "public.h5", "x") as public,
              h5py.File(output / "audit.h5", "x") as audit):
            public.attrs["complete"] = audit.attrs["complete"] = False
            for episode in episodes:
                record = source[f"episodes/{episode}"]
                goal = record["goal_xy"][:]
                start, controls, observations, positions, events, error, mae = shared_prefix(env, record, goal)
                assert len(observations) == PREFIX // STRIDE + 1
                root = audit.create_group(f"episodes/{episode}")
                root.attrs.update(prefix_max_xy_error_m=error, prefix_max_rgb_mae=mae)
                root.create_dataset("departure_state", data=start)
                root.create_dataset("goal_xy", data=goal)
                for repeat in range(REPEATS):
                    turns, noise = assigned_streams(episode, repeat)
                    assert turns == schedules[str(episode)][str(repeat)]
                    mujoco.mj_setState(env.model, env.data, start, state_kind)
                    mujoco.mj_forward(env.model, env.data)
                    np.testing.assert_array_equal(integration_state(env), start)
                    actions = list(controls)
                    arrived, xy, success = list(observations), list(positions), list(events)
                    for raw in range(PREFIX + 1, BUDGET + 1):
                        turn = turns[(raw - PREFIX - 1) // BLOCK]
                        action = feedback_action(env, goal, teacher, noise, quarter_turn=turn)
                        position, hit = execute(env, action, goal)
                        actions.append(action)
                        xy.append(position)
                        success.append(hit)
                        if raw % STRIDE == 0:
                            arrived.append(observe(env))
                    path = f"episodes/{episode}/{repeat}"
                    pixels, proprio = zip(*arrived)
                    group = public.create_group(path)
                    fields = dict(goal_rgb=record["goal_rgb"][:], pixels=pixels, proprio=proprio,
                                  actions=np.asarray(actions).reshape(-1, STRIDE, 8), raw_indices=RECEIPTS)
                    for name, value in fields.items():
                        group.create_dataset(name, data=value, compression="gzip", compression_opts=1)
                    check = audit.create_group(path)
                    check.create_dataset("raw_xy", data=xy)
                    check.create_dataset("raw_success", data=success)
                    check.create_dataset("turns", data=turns)
                public.flush()
                audit.flush()
                print(json.dumps(dict(source_episode=episode, completed=REPEATS)), flush=True)
            public.attrs["complete"] = audit.attrs["complete"] = True
    finally:
        env.close()
    summary = verify(output=output, episodes=episodes)
    summary["seconds"] = time.perf_counter() - began
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def verify(*, output=OUTPUT, episodes=EPISODES):
    frozen = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    assert frozen["fit_source_episodes"] == list(episodes) and frozen["repeats"] == REPEATS
    by_episode, excursions = {}, 0
    with (h5py.File(SOURCE, "r") as source, h5py.File(output / "public.h5", "r") as public,
          h5py.File(output / "audit.h5", "r") as audit):
        assert public.attrs["complete"] and audit.attrs["complete"]
        assert set(public["episodes"]) == set(audit["episodes"]) == set(map(str, episodes))
        for episode in episodes:
            original = source[f"episodes/{episode}"]
            groups = public[f"episodes/{episode}"]
            assert set(groups) == set(map(str, range(REPEATS)))
            goal = audit[f"episodes/{episode}/goal_xy"][:]
            np.testing.assert_array_equal(goal, original["goal_xy"][:])
            hits = []
            for i in range(REPEATS):
                group, check = groups[str(i)], audit[f"episodes/{episode}/{i}"]
                assert set(group) == PUBLIC
                np.testing.assert_array_equal(group["goal_rgb"][:], original["goal_rgb"][:])
                np.testing.assert_array_equal(group["raw_indices"][:], RECEIPTS)
                np.testing.assert_array_equal(group["actions"][:PREFIX//STRIDE], original["actions"][:PREFIX//STRIDE])
                for key, shape in (("pixels", (71, 64, 64, 3)), ("proprio", (71, 27)), ("actions", (70, 5, 8))):
                    assert group[key].shape == shape and np.isfinite(group[key][:]).all()
                assert group["pixels"].dtype == np.uint8 and np.abs(group["actions"][:]).max() <= 1.
                for key in ("pixels", "proprio"):
                    n = PREFIX // STRIDE + 1
                    np.testing.assert_array_equal(group[key][:n], groups["0"][key][:n])
                np.testing.assert_array_equal(check["turns"][:], frozen["schedule"][str(episode)][str(i)])
                success = check["raw_success"][:]
                np.testing.assert_array_equal(success, np.linalg.norm(check["raw_xy"][:] - goal, axis=-1) <= 1.)
                positive = np.flatnonzero(success[1:]) + 1
                hits.append(int(bool(len(positive))))
                excursions += int(bool(len(positive)) and bool((~success[positive[0]:]).any()))
            by_episode[str(episode)] = dict(success=sum(hits), failure=REPEATS-sum(hits), success_by_repeat=hits)
    return dict(by_episode=by_episode, complete=REPEATS*len(episodes),
                mixed_common_prefixes=sum(0 < row["success"] < REPEATS for row in by_episode.values()),
                success_then_left_goal=excursions, recorded_controls=REPEATS*len(episodes)*BUDGET,
                physics_steps=len(episodes)*(PREFIX + REPEATS*(BUDGET-PREFIX)))


def native_witness(*, output=OUTPUT, episodes=EPISODES):
    """Measure empirical covariance at the first five real receipts after divergence."""
    import torch
    from ant_host import AntHost

    verify(output=output, episodes=episodes)
    torch.set_num_threads(2)
    host = AntHost("cpu")
    first = PREFIX // STRIDE + 1
    last = (PREFIX + BLOCK) // STRIDE + 1
    rows, early_hits = [], 0
    with (h5py.File(output / "public.h5", "r") as public, h5py.File(output / "audit.h5", "r") as audit,
          torch.inference_mode()):
        for episode in episodes:
            states, outcomes, first_turns = [], [], []
            for repeat in range(REPEATS):
                key = f"episodes/{episode}/{repeat}"
                group, annotations = public[key], audit[key]
                z, _ = host.encode_rgb(group["pixels"][first:last], group["proprio"][first:last])
                states.append(z.numpy())
                success = annotations["raw_success"][:]
                outcomes.append(int(success[1:].any()))
                early_hits += int(success[1:PREFIX+BLOCK+1].any())
                first_turns.append(int(annotations["turns"][0]))
            states, outcomes, first_turns = map(np.asarray, (states, outcomes, first_turns))
            for turn in (None, -1, 0, 1):
                mask = np.ones(REPEATS, dtype=bool) if turn is None else first_turns == turn
                n = int(mask.sum())
                positive = int(outcomes[mask].sum())
                effect = None
                if 0 < positive < n:
                    contrast = np.einsum("r,rtd->td", outcomes[mask] - positive / n, states[mask]) / n
                    effect = dict(visual_rms=float(np.sqrt(np.square(contrast[:, :256]).mean())),
                                  body_rms=float(np.sqrt(np.square(contrast[:, 256:]).mean())))
                rows.append(dict(source_episode=episode, first_turn=turn, trajectories=n,
                                 successes=positive, covariance=effect))
    return dict(raw_witness_receipts=RECEIPTS[first:last].tolist(), end_label_raw=BUDGET,
                already_succeeded_by_last_receipt=early_hits,
                mixed_same_first_turn=sum(row["first_turn"] is not None and row["covariance"] is not None
                                          for row in rows),
                rows=rows, scope="Empirical development data association, not independent estimation or causation")


def crossed_goal_labels(prefix_xy, tail_xy, goals):
    """Score real controls at the original common deadline. Root hit is recorded separately."""
    prefix_hit = np.linalg.norm(prefix_xy[:, 1:, None] - goals[None, None], axis=-1) <= 1.
    future_hit = np.linalg.norm(tail_xy[:, :, 1:, None] - goals[None, None, None], axis=-1) <= 1.
    return prefix_hit.any(axis=1), future_hit.any(axis=2)


def crossed_contrasts(settled, success):
    """Count physical candidate differences under paired histories and declared goals."""
    from itertools import combinations

    h0, h1 = np.asarray(list(combinations(range(success.shape[0]), 2))).T
    a0, a1 = np.asarray(list(combinations(range(success.shape[1]), 2))).T
    g0, g1 = np.asarray(list(combinations(range(success.shape[2]), 2))).T
    gaps = success[:, a0].astype(np.int8) - success[:, a1].astype(np.int8)
    known = ~settled[h0] & ~settled[h1]
    delta = gaps[h0] - gaps[h1]
    eligible = known[:, g0] & known[:, g1]
    interaction = delta[:, :, g0] - delta[:, :, g1]
    eligible_interaction = np.broadcast_to(eligible[:, None, :], interaction.shape)
    nonzero = (interaction != 0) & eligible_interaction
    flips = (gaps[h0] * gaps[h1] == -1) & known[:, None, :]
    return dict(
        unsettled_history_goals=int((~settled).sum()),
        mixed_history_goals=int(((success.any(axis=1) & ~success.all(axis=1)) & ~settled).sum()),
        eligible_history_goal_pairs=int(eligible.sum()),
        eligible_interactions=int(eligible_interaction.sum()),
        nonzero_interactions=int(nonzero.sum()),
        strong_interactions=int((nonzero & (np.abs(interaction) >= 2)).sum()),
        strict_history_preference_reversals=int(flips.sum()),
        goal_pairs_with_interaction=int(nonzero.any(axis=(0, 1)).sum()),
    )


def replay_crossed_support(*, output=OUTPUT, episodes=EPISODES):
    """Cross the same sealed tail controls after every actual raw50 receipt."""
    from replay_candidate import run_path
    from ogbench.locomaze.maze import make_maze_env

    query = PREFIX + BLOCK
    result = output / "crossed_raw50"
    result.mkdir()
    write_json(result / "protocol.json", dict(
        source_episodes=episodes, query_raw=query, deadline_raw=BUDGET,
        histories=list(range(REPEATS)), candidates=list(range(REPEATS)),
        goals=episodes, input_archive="parent public.h5, episode/repeat",
        primary="original source goal at true raw350 deadline",
        alternative="same-split original goals, scoring-only relabel of actually executed fixed controls",
        settled="any hit after raw0 through raw50 inclusive",
        future_success="1m first hit in raw51..350",
        renderer="no new renders; recorded real RGB available for every real history through raw50",
        exact_checks="actual prefix, on-diagonal suffix, restored states, and changed goal on one tape per episode",
    ))
    os.environ.setdefault("MUJOCO_GL", "glfw")
    env = make_maze_env("ant", "maze", maze_type="medium", ob_type="pixels",
                        render_mode=None, width=64, height=64, camera_name="back", terminate_at_goal=False)
    env._ob_type, env._goal_tol = "states", 1.
    rows = []
    try:
        with (h5py.File(SOURCE, "r") as source, h5py.File(output / "public.h5", "r") as public,
              h5py.File(output / "audit.h5", "r") as actual, h5py.File(result / "labels.h5", "x") as saved):
            if not (public.attrs["complete"] and actual.attrs["complete"]):
                raise ValueError("Crossed replay requires the complete real continuation archive")
            saved.attrs["complete"] = False
            goals = np.stack([source[f"episodes/{ep}/goal_xy"][:] for ep in episodes])
            saved.create_dataset("goal_source_episodes", data=episodes)
            for goal_slot, episode in enumerate(episodes):
                factual = actual[f"episodes/{episode}"]
                archived = public[f"episodes/{episode}"]
                controls = np.stack([archived[str(j)]["actions"][:].reshape(BUDGET, 8) for j in range(REPEATS)])
                if not np.isfinite(controls).all() or (np.abs(controls) > 1).any():
                    raise ValueError("Expected original bounded raw controls")
                truth = np.stack([factual[f"{j}/raw_xy"][:] for j in range(REPEATS)])
                goal = factual["goal_xy"][:]
                np.testing.assert_array_equal(goal, goals[goal_slot])
                np.testing.assert_array_equal(archived["0"]["goal_rgb"][:],
                                              source[f"episodes/{episode}/goal_rgb"][:])
                tail_paths = np.empty((REPEATS, REPEATS, BUDGET-query+1, 2), dtype=truth.dtype)

                def replay(snapshot, tape):
                    path = run_path(env, snapshot, tape, existing_renderer=env.custom_renderer)
                    if path["completed_controls"] != len(tape) or path["error"] is not None:
                        raise RuntimeError(f"Incomplete physical replay: {path['error']}")
                    np.testing.assert_array_equal(path["initial_integration_state"], snapshot)
                    return path["xy"]

                env.cur_goal_xy = goal.copy()
                start = factual["departure_state"][:]
                for history in range(REPEATS):
                    recent = replay(start, controls[history, PREFIX:query])
                    np.testing.assert_array_equal(recent, truth[history, PREFIX:query+1])
                    at_query = integration_state(env)
                    for candidate in range(REPEATS):
                        tail_paths[history, candidate] = replay(at_query, controls[candidate, query:])
                    np.testing.assert_array_equal(tail_paths[history, history], truth[history, query:])
                    if history == 0:
                        env.cur_goal_xy = goals[(goal_slot+1) % len(goals)].copy()
                        np.testing.assert_array_equal(replay(at_query, controls[0, query:]), tail_paths[0, 0])
                        env.cur_goal_xy = goal.copy()

                settled, active_success = crossed_goal_labels(truth[:, :query+1], tail_paths, goals)
                original = active_success[:, :, goal_slot] | settled[:, None, goal_slot]
                diagonal = original.diagonal()
                archived_success = np.array([factual[f"{j}/raw_success"][1:].any() for j in range(REPEATS)])
                np.testing.assert_array_equal(diagonal, archived_success)
                group = saved.create_group(f"episodes/{episode}")
                for key, data in (("settled", settled), ("future_success", active_success),
                                  ("raw_tail_xy", tail_paths)):
                    group.create_dataset(key, data=data, compression="gzip", compression_opts=1)
                stats = crossed_contrasts(settled, active_success)
                row = dict(episode=episode, original_goal_successes=int(original.sum()),
                           original_goal_mixed_histories=int((original.any(axis=1) & ~original.all(axis=1)).sum()),
                           archived_diagonal_successes=int(diagonal.sum()), **stats)
                rows.append(row)
                saved.flush()
                print(json.dumps(row), flush=True)
            saved.attrs["complete"] = True
    finally:
        if env.custom_renderer is not None:
            env.custom_renderer.close()
        env.close()
    summary = dict(roots=len(rows), crossed_paths=len(rows)*REPEATS**2, deadline_raw=BUDGET,
                   roots_with_interaction=sum(row["nonzero_interactions"] > 0 for row in rows),
                   roots_with_strict_history_reversal=sum(row["strict_history_preference_reversals"] > 0 for row in rows),
                   rows=rows)
    write_json(result / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)


def replay_crossed_first_block(*, output=OUTPUT, episodes=EPISODES):
    """Render only the verified raw55 endpoint of each sealed crossed tail."""
    from replay_candidate import run_path
    from ogbench.locomaze.maze import make_maze_env

    query = PREFIX + BLOCK
    panel = output / "crossed_raw50"
    protocol = json.loads((panel / "protocol.json").read_text(encoding="utf-8"))
    if protocol["source_episodes"] != list(episodes) or protocol["query_raw"] != query:
        raise ValueError("Expected the original crossed source split and query")
    histories, candidates = protocol["histories"], protocol["candidates"]
    end = query + STRIDE
    os.environ.setdefault("MUJOCO_GL", "glfw")
    env = make_maze_env("ant", "maze", maze_type="medium", ob_type="pixels",
                        render_mode=None, width=64, height=64, camera_name="back", terminate_at_goal=False)
    env._ob_type, env._goal_tol = "states", 1.
    try:
        with (h5py.File(output / "public.h5", "r") as public, h5py.File(output / "audit.h5", "r") as audit,
              h5py.File(panel / "labels.h5", "r") as labels,
              h5py.File(panel / "raw55_observations.h5", "x") as saved):
            if not all(data.attrs["complete"] for data in (public, audit, labels)):
                raise ValueError("Complete original replay and observations are required")
            saved.attrs.update(complete=False, query_raw=query, observation_raw=end,
                               exact_checks="integration restore, crossed XY, root and diagonal RGB/body")
            for name, indices in (("histories", histories), ("candidates", candidates)):
                saved.create_dataset(name, data=indices)
            for episode in episodes:
                path = f"episodes/{episode}"
                physical, tracks, truth = audit[path], public[path], labels[f"{path}/raw_tail_xy"]
                env.cur_goal_xy = physical["goal_xy"][:]
                base = physical["departure_state"][:]
                pixels = np.empty((len(histories), len(candidates), 64, 64, 3), dtype=np.uint8)
                body = np.empty((len(histories), len(candidates), 27), dtype=np.float32)
                tails = {c: tracks[f"{c}/actions"][query//STRIDE] for c in candidates}

                def replay(state, controls, expected):
                    actual = run_path(env, state, controls, existing_renderer=env.custom_renderer)
                    if actual["error"] is not None or actual["completed_controls"] != len(controls):
                        raise RuntimeError(f"Invalid first-block replay: {actual['error']}")
                    np.testing.assert_array_equal(actual["initial_integration_state"], state)
                    np.testing.assert_array_equal(actual["xy"], expected)

                for i, history in enumerate(histories):
                    track = tracks[str(history)]
                    incoming = track["actions"][PREFIX//STRIDE:query//STRIDE].reshape(-1, 8)
                    replay(base, incoming, physical[f"{history}/raw_xy"][PREFIX:query+1])
                    root = integration_state(env)
                    image, proprio = observe(env)
                    np.testing.assert_array_equal(image, track["pixels"][query//STRIDE])
                    np.testing.assert_array_equal(proprio, track["proprio"][query//STRIDE])
                    for j, candidate in enumerate(candidates):
                        replay(root, tails[candidate], truth[i, j, :STRIDE+1])
                        pixels[i, j], body[i, j] = observe(env)
                    diagonal = candidates.index(history)
                    np.testing.assert_array_equal(pixels[i, diagonal], track["pixels"][end//STRIDE])
                    np.testing.assert_array_equal(body[i, diagonal], track["proprio"][end//STRIDE])
                group = saved.create_group(path)
                group.create_dataset("pixels", data=pixels, compression="gzip", compression_opts=1)
                group.create_dataset("proprio", data=body)
                saved.flush()
                print(json.dumps(dict(episode=episode, verified_endpoints=len(histories)*len(candidates))), flush=True)
            saved.attrs["complete"] = True
    finally:
        if env.custom_renderer is not None:
            env.custom_renderer.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--teacher-python", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--verify-native", action="store_true")
    parser.add_argument("--replay-crossed", action="store_true")
    parser.add_argument("--replay-first-block", action="store_true")
    args = parser.parse_args()
    panel = (dict(output=OUTPUT.with_name("activity_support_development"), episodes=DEVELOPMENT)
             if args.development else {})
    if args.replay_crossed:
        replay_crossed_support(**panel)
    elif args.replay_first_block:
        replay_crossed_first_block(**panel)
    elif args.verify_native:
        report = native_witness(**panel)
        write_json(panel.get("output", OUTPUT) / "native_witness.json", report)
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}, allow_nan=False))
    elif args.verify_only:
        print(json.dumps(verify(**panel), indent=2, allow_nan=False))
    elif args.teacher_python is not None:
        collect(args.teacher_python, **panel)
    else:
        parser.error("Supply the existing actor interpreter with --teacher-python")


if __name__ == "__main__":
    main()
