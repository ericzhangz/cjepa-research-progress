"""Locked official FourRoom prefixes and finite, physically executed menus.

The scorer archive contains RGB and controls only. All environment truth,
candidate identities, success labels and replay diagnostics are separate.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "prbd_lewm_tension_20261130/benchmark_runtime/H-JEPA"
ASSET = HERE / "assets/fourroom_tp35_cross2_goal75_n50_d1.pt"
ROOTS, TASKS, DEADLINE, EXPERT_END, STRIDE = (25, 50), tuple(range(24)), 210, 75, 5
ANGLES = np.asarray((0, 45, -45, 90, -90, 135, -135, 180), dtype=np.float64)
PUBLIC_KEYS = {
    "task_id", "root_raw", "split", "pixels", "goal", "history_steps",
    "history_mask", "history_raw", "prefix_action", "prefix_action_mask",
    "candidates", "candidate_lengths", "candidate_mask", "main_candidate_mask",
}


def json_file(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def image(value):
    result = array(value)
    if result.shape == (3, 224, 224):
        result = result.transpose(1, 2, 0)
    if result.shape != (224, 224, 3) or result.dtype != np.uint8:
        raise ValueError(f"Expected actual 224px RGB, got {result.shape}/{result.dtype}")
    return result.copy()


def load_pack(path):
    if not path.is_file() or path.name.endswith(".part"):
        raise FileNotFoundError(f"Need the complete official task pack: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if len(payload["data"]) != 50:
        if (len(payload["data"]) != 24 or payload.get("subset_original_task_ids") != list(TASKS)
                or payload.get("all_selected_frames_complete") is not True
                or payload.get("source_original_task_count") != 50):
            raise ValueError("Need the official 50-task pack or its complete first-24-task subset")
    for task in TASKS:
        ep = payload["data"][task]
        if (array(ep["pixels"]).shape != (76, 3, 224, 224)
                or array(ep["action"]).shape != (75, 2)
                or array(ep["state"]).shape != (76, 2)
                or array(ep["distractor_xy"]).shape != (76, 5, 2)):
            raise ValueError(f"Unexpected released control/frame layout for task {task}")
        controls = array(ep["action"])
        if not np.isfinite(controls).all() or np.max(np.abs(controls)) > 1:
            raise ValueError("Released controls must be finite and within the original bounds")
        ticks = array(ep["step_idx"]).reshape(-1)
        np.testing.assert_array_equal(ticks - ticks[0], np.arange(76))
    return payload


def configuration(code):
    from omegaconf import OmegaConf

    path = code / "h_jepa/config/eval/fourroom_flat.yaml"
    cfg = OmegaConf.load(path)
    cfg.world.max_episode_steps = 2 * DEADLINE
    world = OmegaConf.to_container(cfg.world, resolve=True)
    if (world.pop("env_name") != "swm/FourRoomDistractors-v0"
            or world.pop("history_size") != 1 or world.pop("frame_skip") != 1):
        raise ValueError("The published raw-control environment contract changed")
    world.pop("num_envs")
    if int(cfg.eval.eval_budget) != DEADLINE:
        raise ValueError("The official flat evaluation deadline changed")
    # The source pack explicitly ends at raw75; YAML's goal_offset_steps=60
    # does not select the final frame when an evaluation task pack is loaded.
    return path, world


def restore_task(ep, kwargs, metadata):
    """Repeat evaluate_from_dataset's seed, variation and setup callables."""
    import gymnasium as gym
    import stable_worldmodel  # Registers the official environment.

    del stable_worldmodel
    env = gym.make("swm/FourRoomDistractors-v0", render_mode="rgb_array", **kwargs)
    variations = {key.removeprefix("variation."): array(value)[0].copy()
                  for key, value in ep.items() if key.startswith("variation.")}
    options = {}
    if variations:
        options = dict(variation=list(variations), variation_values=variations)
    # Released FourRoom sequences omit a seed column; task_info retains the
    # actual source seed. Its explicit use is documented in this protocol.
    seed = int(metadata["seed"])
    if "seed" in ep and int(array(ep["seed"])[0].item()) != seed:
        raise ValueError("Published task metadata and sequence seeds disagree")
    env.reset(seed=seed, options=options)
    base = env.unwrapped
    base._set_closed_door_idx(array(ep["closed_door_idx"])[0])
    base._set_state(array(ep["state"])[0])
    base._set_goal_state(array(ep["state"])[-1])
    base._set_distractor_positions(array(ep["distractor_xy"])[0])
    if (base.agent_speed != 2.5 or base.agent_radius_init != 3.5
            or base.terminate_on_goal is not True or base.retarget_on_goal):
        raise ValueError("Expected the unmodified official FourRoom dynamics and termination")
    return env, seed


def fact(env):
    base = env.unwrapped
    return (array(base.agent_position).copy(), array(base.distractor_positions).copy(),
            float(base._distance_to_target()))


def advance(env, action):
    _, _, terminated, truncated, info = env.step(np.asarray(action, dtype=np.float32))
    xy, distractors, distance = fact(env)
    if bool(terminated) != (distance < 16.0) or truncated:
        raise RuntimeError("Step violated the original strict-16px termination contract")
    if not np.isfinite(xy).all():
        raise RuntimeError("Nonfinite actual position")
    return xy, distractors, distance, bool(terminated)


def rng_record(env):
    base = env.unwrapped
    return json.dumps({
        "environment": base.np_random.bit_generator.state,
        "distractor_controller": base._distractor_controller.rng.bit_generator.state,
    }, sort_keys=True)


def menu(ep, task, root):
    length = DEADLINE - root
    expert = np.zeros((length, 2), dtype=np.float32)
    expert[:EXPERT_END-root] = array(ep["action"])[root:EXPERT_END]
    commands = []
    for angle in ANGLES:
        theta = np.deg2rad(angle)
        rotation = np.asarray(((np.cos(theta), -np.sin(theta)),
                               (np.sin(theta), np.cos(theta))), dtype=np.float64)
        candidate = expert.copy()
        candidate[:5] = np.clip(candidate[:5].astype(np.float64) @ rotation.T, -1, 1)
        commands.append(candidate)
    commands.append(np.zeros_like(expert))
    permutation = np.random.default_rng(np.random.SeedSequence([42, task, root])).permutation(9)
    return np.asarray(commands, dtype=np.float32)[permutation], permutation


def allocate(count):
    public = dict(
        task_id=np.zeros(count, np.int64), root_raw=np.zeros(count, np.int64),
        split=np.zeros(count, np.int8), pixels=np.zeros((count, 11, 224, 224, 3), np.uint8),
        goal=np.zeros((count, 224, 224, 3), np.uint8),
        history_steps=np.zeros(count, np.int64), history_mask=np.zeros((count, 11), bool),
        history_raw=np.full((count, 11), -1, np.int64),
        prefix_action=np.zeros((count, 50, 2), np.float32),
        prefix_action_mask=np.zeros((count, 50), bool),
        candidates=np.zeros((count, 9, 185, 2), np.float32),
        candidate_lengths=np.zeros((count, 9), np.int64),
        candidate_mask=np.zeros((count, 9, 185), bool),
        main_candidate_mask=np.zeros((count, 9), bool),
    )
    audit = dict(
        task_id=np.zeros(count, np.int64), root_raw=np.zeros(count, np.int64),
        seed=np.zeros(count, np.int64), goal_xy=np.zeros((count, 2), np.float32),
        closed_door_idx=np.zeros(count, np.int64),
        candidate_source_id=np.zeros((count, 9), np.int64),
        candidate_angle_deg=np.full((count, 9), np.nan, np.float64),
        prefix_success=np.zeros(count, bool), prefix_first_hit=np.full(count, -1, np.int64),
        success=np.zeros((count, 9), bool), future_success=np.zeros((count, 9), bool),
        final_success=np.zeros((count, 9), bool),
        first_hit=np.full((count, 9), -1, np.int64),
        raw_xy=np.zeros((count, 9, 211, 2), np.float32),
        raw_distractor_xy=np.zeros((count, 9, 211, 5, 2), np.float32),
        raw_distance=np.zeros((count, 9, 211), np.float32),
        raw_terminated=np.zeros((count, 9, 211), bool),
        endpoint_raw=np.asarray((205, 210), np.int64),
        endpoint_pixels=np.zeros((count, 9, 2, 224, 224, 3), np.uint8),
        source_prefix_max_xy_error=np.zeros(count, np.float64),
        source_prefix_max_rgb_mae=np.zeros(count, np.float64),
        source_prefix_xy_error=np.full((count, 51), np.nan, np.float64),
        source_prefix_rgb_mae=np.full((count, 11), np.nan, np.float64),
        source_prefix_rgb_max_abs=np.full((count, 11), -1, np.int16),
        source_prefix_pixels=np.zeros((count, 11, 224, 224, 3), np.uint8),
    )
    return public, audit


def collect(pack_path, code, output, *, demo=False):
    payload = load_pack(pack_path)
    config_path, kwargs = configuration(code)
    cases = [(0, 25)] if demo else [(task, root) for task in TASKS for root in ROOTS]
    output.mkdir()
    json_file(output / "protocol.json", dict(
        schema="official_fourroom_fixed_menu_v1", source=str(pack_path),
        official_config=str(config_path), physical_kwargs=kwargs,
        tasks=list(TASKS), fit_tasks=list(range(16)), evaluation_tasks=list(range(16, 24)),
        cases=cases, demonstration_only=demo, deadline_raw=DEADLINE,
        source_expert_controls=75, roots_raw=ROOTS, observed_raw_stride=5,
        menu_angles_deg=ANGLES.tolist(), rotated_prefix_controls=5,
        zero_controls_after_raw=75, diagnostic_zero_candidate=True,
        ordering="permutation(9), independent default_rng SeedSequence([42,task,root])",
        success="OR of actual terminated over raw1..210, strict distance<16; raw0 excluded",
        continuation="Official evaluator also steps through the budget, retaining cumulative termination",
        restoration="published metadata seed; official variation/setup; deepcopy whole Gym environment at root",
        reset_seed_source="published task_info.tasks[task].seed; sequence seed column is absent",
        replay_scope="new actual fixed-seed replay; distractors may differ from the source expert frames",
        scorer_keys=sorted(PUBLIC_KEYS), truth_file="evaluation_labels.npz",
        no_candidate_selection_or_retry=True,
    ))
    public, audit = allocate(len(cases))
    snapshots = {}
    began = time.perf_counter()
    for task in sorted({task for task, _ in cases}):
        ep = payload["data"][task]
        env, seed = restore_task(ep, kwargs, payload["task_info"]["tasks"][task])
        xy, distractors, distance = fact(env)
        path, distractor_path, distances, events = [xy], [distractors], [distance], [False]
        frames = [image(env.render())]
        for raw in range(1, max(root for number, root in cases if number == task) + 1):
            xy, distractors, distance, hit = advance(env, array(ep["action"])[raw-1])
            path.append(xy)
            distractor_path.append(distractors)
            distances.append(distance)
            events.append(hit)
            if raw % STRIDE == 0:
                frames.append(image(env.render()))
            if (task, raw) not in cases:
                continue
            index = cases.index((task, raw))
            root, length, frame_count = raw, DEADLINE-raw, raw//STRIDE+1
            root_env = deepcopy(env)
            root_rng = rng_record(root_env)
            # The variation space contains constructor-local callables. Its
            # fixed definition is the official configuration, not runtime.
            snapshots[f"{task}:{root}"] = dict(
                unwrapped_runtime={key: deepcopy(value) for key, value in root_env.unwrapped.__dict__.items()
                                   if key != "variation_space"},
                time_limit_elapsed_steps=root_env._elapsed_steps, rng=root_rng,
            )
            candidate_actions, permutation = menu(ep, task, root)
            public["task_id"][index], public["root_raw"][index] = task, root
            public["split"][index] = int(task >= 16)
            public["pixels"][index, :frame_count] = frames
            public["goal"][index] = image(ep["pixels"][-1])
            public["history_steps"][index] = frame_count
            public["history_mask"][index, :frame_count] = True
            public["history_raw"][index, :frame_count] = np.arange(0, root+1, STRIDE)
            public["prefix_action"][index, :root] = array(ep["action"])[:root]
            public["prefix_action_mask"][index, :root] = True
            public["candidates"][index, :, :length] = candidate_actions
            public["candidate_lengths"][index] = length
            public["candidate_mask"][index, :, :length] = True
            public["main_candidate_mask"][index] = permutation < 8
            audit["task_id"][index], audit["root_raw"][index], audit["seed"][index] = task, root, seed
            audit["goal_xy"][index] = array(ep["state"])[-1]
            audit["closed_door_idx"][index] = int(array(ep["closed_door_idx"])[0])
            audit["candidate_source_id"][index] = permutation
            audit["candidate_angle_deg"][index, permutation < 8] = ANGLES[permutation[permutation < 8]]
            prior = np.flatnonzero(events[1:]) + 1
            audit["prefix_success"][index] = bool(len(prior))
            audit["prefix_first_hit"][index] = int(prior[0]) if len(prior) else -1
            error = np.linalg.norm(np.asarray(path) - array(ep["state"])[:root+1], axis=-1)
            audit["source_prefix_max_xy_error"][index] = error.max()
            audit["source_prefix_xy_error"][index, :root+1] = error
            source_rgb = array(ep["pixels"])[np.arange(0, root+1, STRIDE)].transpose(0, 2, 3, 1)
            difference = np.abs(np.asarray(frames).astype(np.int16)-source_rgb.astype(np.int16))
            audit["source_prefix_rgb_mae"][index, :frame_count] = difference.mean((1, 2, 3))
            audit["source_prefix_rgb_max_abs"][index, :frame_count] = difference.max((1, 2, 3))
            audit["source_prefix_pixels"][index, :frame_count] = source_rgb
            audit["source_prefix_max_rgb_mae"][index] = difference.mean((1, 2, 3)).max()
            if error.max() > 1e-4:
                raise RuntimeError(f"Published ego prefix did not replay: task={task}, root={root}, error={error.max()}")
            for slot, actions in enumerate(candidate_actions):
                branch = deepcopy(root_env)
                if rng_record(branch) != root_rng:
                    raise RuntimeError("Candidate environment RNG/controller did not restore")
                np.testing.assert_array_equal(image(branch.render()), frames[-1])
                audit["raw_xy"][index, slot, :root+1] = path
                audit["raw_distractor_xy"][index, slot, :root+1] = distractor_path
                audit["raw_distance"][index, slot, :root+1] = distances
                audit["raw_terminated"][index, slot, :root+1] = events
                for offset, action in enumerate(actions, 1):
                    tick = root + offset
                    position, moving, dist, hit = advance(branch, action)
                    audit["raw_xy"][index, slot, tick] = position
                    audit["raw_distractor_xy"][index, slot, tick] = moving
                    audit["raw_distance"][index, slot, tick] = dist
                    audit["raw_terminated"][index, slot, tick] = hit
                    if tick in (205, 210):
                        audit["endpoint_pixels"][index, slot, int(tick == 210)] = image(branch.render())
                hits = np.flatnonzero(audit["raw_terminated"][index, slot, 1:]) + 1
                audit["success"][index, slot] = bool(len(hits))
                audit["future_success"][index, slot] = audit["raw_terminated"][index, slot, root+1:].any()
                audit["final_success"][index, slot] = audit["raw_terminated"][index, slot, -1]
                audit["first_hit"][index, slot] = int(hits[0]) if len(hits) else -1
                branch.close()
            print(json.dumps(dict(task=task, root=root, completed=index+1,
                                  seconds=time.perf_counter()-began)), flush=True)
        env.close()
    np.savez_compressed(output / "scorer_inputs.npz", **public)
    np.savez_compressed(output / "evaluation_labels.npz", **audit)
    with (output / "audit_root_snapshots.pkl").open("xb") as stream:
        pickle.dump(snapshots, stream, protocol=pickle.HIGHEST_PROTOCOL)
    result = verify_output(output)
    result["elapsed_seconds"] = time.perf_counter()-began
    json_file(output / "summary.json", result)
    print(json.dumps(result), flush=True)


def verify_output(output):
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    payload = load_pack(Path(protocol["source"]))
    with (np.load(output / "scorer_inputs.npz", allow_pickle=False) as data,
          np.load(output / "evaluation_labels.npz", allow_pickle=False) as audit):
        if set(data.files) != PUBLIC_KEYS:
            raise ValueError("Unexpected public fields")
        count = len(protocol["cases"])
        np.testing.assert_array_equal(data["task_id"], np.asarray(protocol["cases"])[:, 0])
        np.testing.assert_array_equal(data["root_raw"], np.asarray(protocol["cases"])[:, 1])
        np.testing.assert_array_equal(data["split"], data["task_id"] >= 16)
        for row, (task, root) in enumerate(protocol["cases"]):
            length, frames = DEADLINE-root, root//STRIDE+1
            ep = payload["data"][task]
            expected_commands, permutation = menu(ep, task, root)
            np.testing.assert_array_equal(data["candidates"][row, :, :length], expected_commands)
            np.testing.assert_array_equal(audit["candidate_source_id"][row], permutation)
            np.testing.assert_array_equal(data["main_candidate_mask"][row], permutation < 8)
            np.testing.assert_array_equal(data["prefix_action"][row, :root], array(ep["action"])[:root])
            np.testing.assert_array_equal(data["goal"][row], image(ep["pixels"][-1]))
            source_frames = array(ep["pixels"])[np.arange(0, root+1, STRIDE)].transpose(0, 2, 3, 1)
            np.testing.assert_array_equal(audit["source_prefix_pixels"][row, :frames], source_frames)
            differences = np.abs(data["pixels"][row, :frames].astype(np.int16)-source_frames.astype(np.int16))
            np.testing.assert_array_equal(audit["source_prefix_rgb_max_abs"][row, :frames],
                                          differences.max((1, 2, 3)))
            np.testing.assert_allclose(audit["source_prefix_rgb_mae"][row, :frames],
                                       differences.mean((1, 2, 3)), atol=0, rtol=0)
            if data["history_steps"][row] != frames or data["main_candidate_mask"][row].sum() != 8:
                raise ValueError("Invalid actual prefix or menu membership")
            np.testing.assert_array_equal(data["history_mask"][row], np.arange(11) < frames)
            np.testing.assert_array_equal(data["prefix_action_mask"][row], np.arange(50) < root)
            np.testing.assert_array_equal(data["candidate_lengths"][row], np.full(9, length))
            np.testing.assert_array_equal(data["candidate_mask"][row],
                                          np.broadcast_to(np.arange(185) < length, (9, 185)))
            if (data["pixels"][row, frames:].any() or data["prefix_action"][row, root:].any()
                    or data["candidates"][row, :, length:].any()
                    or np.max(np.abs(data["candidates"][row])) > 1):
                raise ValueError("Padding or control bounds violated")
            for slot, identity in enumerate(audit["candidate_source_id"][row]):
                controls = data["candidates"][row, slot]
                if identity == 8 and controls.any():
                    raise ValueError("Diagnostic zero is not zero")
                if controls[EXPERT_END-root:length].any():
                    raise ValueError("A command after raw75 was changed")
            distance = np.linalg.norm(audit["raw_xy"][row]-audit["goal_xy"][row], axis=-1)
            expected = distance < 16
            expected[:, 0] = False
            np.testing.assert_array_equal(audit["raw_terminated"][row], expected)
            np.testing.assert_array_equal(audit["success"][row], expected[:, 1:].any(1))
            np.testing.assert_array_equal(audit["future_success"][row], expected[:, root+1:].any(1))
            np.testing.assert_array_equal(audit["final_success"][row], expected[:, -1])
            if audit["prefix_success"][row] != expected[0, 1:root+1].any():
                raise ValueError("The shared-prefix settlement label changed")
            np.testing.assert_allclose(audit["raw_distance"][row], distance, rtol=1e-6, atol=2e-5)
            first = np.asarray([int(np.flatnonzero(values)[0]) if values.any() else -1
                                for values in expected])
            np.testing.assert_array_equal(audit["first_hit"][row], first)
        main = data["main_candidate_mask"]
        labels = audit["success"]
        unsettled = ~audit["prefix_success"]
        oracle = (labels & main).any(1)
        mixed = np.asarray([len(np.unique(labels[i, main[i]])) == 2 for i in range(count)])
        return dict(
            roots=count, tasks=int(len(np.unique(data["task_id"]))),
            main_candidates=int(main.sum()), diagnostic_candidates=int((~main).sum()),
            prefix_settled_roots=int(audit["prefix_success"].sum()),
            unsettled_roots=int(unsettled.sum()),
            unsettled_mixed_menu_roots=int((unsettled & mixed).sum()),
            unsettled_main_oracle_success=int((unsettled & oracle).sum()),
            source_prefix_max_xy_error=float(audit["source_prefix_max_xy_error"].max()),
            source_prefix_max_rgb_mae=float(audit["source_prefix_max_rgb_mae"].max()),
            fit_roots=int((data["split"] == 0).sum()), evaluation_roots=int((data["split"] == 1).sum()),
            complete=True, no_model_or_scorer_loaded=True,
            physical_control_calls=int(sum(max(root for number, root in protocol["cases"] if number == task)
                                           for task in set(data["task_id"].tolist()))
                                       + data["candidate_lengths"].sum()),
            public_history_controls=int(data["prefix_action_mask"].sum()),
            public_schema={key: dict(shape=list(data[key].shape), dtype=str(data[key].dtype))
                           for key in sorted(PUBLIC_KEYS)},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inspect", "demo", "collect", "verify"))
    parser.add_argument("--task-pack", type=Path, default=ASSET)
    parser.add_argument("--code-root", type=Path, default=CODE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.code_root / "h_jepa"), str(args.code_root)]
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    output = args.output or HERE / ("collect_demo" if args.mode == "demo" else "collect")
    if args.mode == "verify":
        result = verify_output(output)
        json_file(output / "verification.json", result)
        print(json.dumps(result), flush=True)
    elif args.mode == "inspect":
        payload = load_pack(args.task_pack)
        print(json.dumps(dict(tasks=len(payload["data"]), fields={
            key: dict(shape=list(array(value).shape), dtype=str(array(value).dtype))
            for key, value in payload["data"][0].items()
            if torch.is_tensor(value) or isinstance(value, np.ndarray)})), flush=True)
    else:
        collect(args.task_pack, args.code_root, output, demo=args.mode == "demo")


if __name__ == "__main__":
    main()
