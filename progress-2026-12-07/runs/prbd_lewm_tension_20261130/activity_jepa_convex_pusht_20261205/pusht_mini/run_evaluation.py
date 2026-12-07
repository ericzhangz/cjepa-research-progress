"""Fixed author-data PushT mini evaluation; never imports a PushObj environment.

Preparation/check modes execute no environment action or CEM search. Evaluation
requires --run. This is a local eight-task comparison, not the author benchmark.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
import types

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
SWM = WORK / "benchmark_runtime/H-JEPA/stable_worldmodel"
PYMUNK = WORK / "benchmark_runtime/ant_preflight_venv/Lib/site-packages/pymunk"
sys.path.insert(0, str(WORK))
from activity_jepa import ActivityJEPA
from gile_lewm import make_host
from lewm_context import LatentContext


def source_module(name, path, package=False):
    spec = importlib.util.spec_from_file_location(name, path,
        submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_environment_class():
    """Load unchanged source modules with their actual Pymunk7 dependency.

    Camera's Transformers4.46 matches the pretrained host. Its Pymunk6 does not
    implement this source's on_collision API. Select the existing ABI-compatible
    Pymunk7 explicitly; do not monkeypatch either physics API or environment.
    Package namespaces avoid importing H-JEPA's unrelated training/world stack.
    """
    if "stable_worldmodel" in sys.modules or "pymunk" in sys.modules:
        raise RuntimeError("Run in a fresh process to bind the explicit environment dependencies")
    # Existing supplemental pure-Python dependencies (loguru/win32_setctime)
    # come after camera's own packages, preserving its Transformers4/Torch.
    sys.path.append(str(PYMUNK.parent))
    sys.path.insert(1, str(WORK / "pushobj_import_overlay"))  # existing CPython3.10 Shapely binary only
    source_module("pymunk", PYMUNK / "__init__.py", package=True)
    for name, path in (("stable_worldmodel", SWM), ("stable_worldmodel.envs", SWM / "envs"),
                       ("stable_worldmodel.envs.pusht", SWM / "envs/pusht")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    package = sys.modules["stable_worldmodel"]
    package.utils = source_module("stable_worldmodel.utils", SWM / "utils.py")
    package.spaces = source_module("stable_worldmodel.spaces", SWM / "spaces.py")
    source_module("stable_worldmodel.envs.utils", SWM / "envs/utils.py")
    module = source_module("stable_worldmodel.envs.pusht.env", SWM / "envs/pusht/env.py")
    return module.PushT


def load_models(device, checkpoint):
    host = make_host("pusht", device).eval().requires_grad_(False)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    core = ActivityJEPA(saved["dim"], saved["heads"], saved["K"]).to(device)
    core.load_state_dict(saved["activity_state_dict"], strict=True)
    core.eval().requires_grad_(False)
    if host.latent_dim != saved["dim"]:
        raise ValueError("The activity checkpoint and native visual space differ")
    return host, core


def reset_task(PushT, task):
    env = PushT(resolution=224, relative=True, render_mode="rgb_array")
    # Exactly the source environment's recorded-state restoration semantics.
    env.reset(seed=0, options={"variation": []})
    # Original eval.py resets, then invokes these two dataset callables.
    # Passing a contact goal through reset would physically step that goal
    # before the initial state and leave unrecorded block motion behind.
    env._set_state(task["state"][0].copy())
    env._set_goal_state(task["state"][25].copy())
    return env, np.asarray(env.render(), dtype=np.uint8).copy()


def success_record(env, goal, state):
    success, distance = env.eval_state(goal, state)
    difference = abs(float(goal[4] - state[4]))
    wrapped = min(difference, 2*np.pi-difference)
    position = float(np.linalg.norm(goal[:4]-state[:4]))
    independent = position < 20 and wrapped < np.pi/9
    if bool(success) != independent:
        raise AssertionError("The native PushT success predicate and independent calculation disagree")
    return dict(success=bool(success), state_distance=float(distance),
                joint_position_error=position, wrapped_angle_error=wrapped)


def state_values(state, arm):
    context = state.context if arm == "trained_activity" else state
    return tuple(x.clone() for x in (context.states, context.actions,
        state.work if arm == "trained_activity" else None) if x is not None)


def assert_readonly(before, state, arm):
    after = state_values(state, arm)
    if len(before) != len(after) or any(not torch.equal(a, b) for a, b in zip(before, after)):
        raise AssertionError("Private candidate evaluation mutated the committed factual state")


def private_predictions(host, core, state, arm, actions):
    if arm == "trained_activity":
        return core.rollout(state, actions[None], host.predict)[0]
    return state.repeat_interleave(len(actions)).rollout(actions, host.predict)


def native_cost(host, predictions, goal):
    count = len(predictions)
    return host.model.criterion({"predicted_emb": predictions[None],
                                "goal_emb": goal[:, None, None].expand(1, count, 1, -1)})[0]


def cem_plan(host, core, state, arm, goal, horizon, generator, warm):
    """CEM: 128 samples, 15 updates, 13 elites, final elite mean.

    Literal sampling/update equations of released stable-worldmodel CEM:
    normalized Gaussian coordinates, forced current mean, population std.
    Every new solve resets std to one; the previous unexecuted mean is reused.
    """
    mean = goal.new_zeros((horizon, host.action_dim))
    if warm is not None:
        mean[:len(warm)] = warm
    scale = torch.ones_like(mean)
    candidates_log, costs_log = [], []
    before = state_values(state, arm)
    for _ in range(15):
        noise = torch.randn((128, horizon, host.action_dim), generator=generator, dtype=goal.dtype)
        candidates = noise.to(goal.device) * scale + mean
        candidates[0] = mean
        predicted = private_predictions(host, core, state, arm, candidates)
        costs = native_cost(host, predicted, goal)
        if not torch.isfinite(costs).all():
            raise FloatingPointError("Nonfinite native candidate costs")
        elite = candidates[torch.topk(costs, 13, largest=False).indices]
        candidates_log.append(candidates.cpu().numpy())
        costs_log.append(costs.cpu().numpy())
        mean, scale = elite.mean(0), elite.std(0, correction=0)
    assert_readonly(before, state, arm)
    if not torch.isfinite(mean).all():
        raise FloatingPointError("Nonfinite final CEM mean")
    return mean, np.stack(candidates_log), np.stack(costs_log)


def json_write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def tasks_from_file():
    with np.load(HERE / "TASKS.npz", allow_pickle=False) as data:
        return [dict(episode=int(data["episode"][i]), source_start_row=int(data["source_start_row"][i]),
                     rgb=data["rgb"][i].copy(), state=data["state"][i].copy(),
                     actions=data["actions"][i].copy()) for i in range(8)]


@torch.no_grad()
def check(PushT, tasks, host, core):
    import pygame
    import pymunk
    import transformers
    records = []
    for task in tasks:
        env, image = reset_task(PushT, task)
        current = env._get_obs()
        difference = np.abs(image.astype(np.int16)-task["rgb"][0].astype(np.int16))
        record = dict(episode=task["episode"], initial_state_max_abs_error=float(np.max(np.abs(current-task["state"][0]))),
                      initial_rgb_equal=bool(np.array_equal(image, task["rgb"][0])),
                      initial_rgb_mean_abs_difference=float(difference.mean()),
                      initial_rgb_max_abs_difference=int(difference.max()),
                      initial_eval=success_record(env, task["state"][25], current))
        # The author's setter advances physics once. Mid-trajectory states
        # contain nonzero velocity, so record actual drift rather than pretend
        # that the 7-D dataset state restores the complete simulator state.
        if not np.isfinite(current).all():
            raise FloatingPointError("Native reset returned nonfinite state")
        if env.window is not None:
            raise AssertionError("Headless reset opened a display window")
        if task["episode"] == 0:
            Image.fromarray(image).save(HERE / "preflight_rendered_initial.png")
            Image.fromarray(task["rgb"][0]).save(HERE / "preflight_recorded_initial.png")
            Image.fromarray(task["rgb"][-1]).save(HERE / "preflight_recorded_goal.png")
        records.append(record)
        env.close()
    # One recorded block: no action is sent to the simulator.
    task = tasks[0]
    encoded = host.encode_rgb(task["rgb"][[0, 1, -1]])
    initial, arrived, goal = encoded[:1], encoded[1:2], encoded[2:]
    action = host.pack_actions(torch.as_tensor(task["actions"][:5])[None])
    context = LatentContext.start(initial, host.history_length)
    prediction = context.rollout(action[:, None], host.predict)
    activity = core.start(initial, host.history_length)
    prepared = core.prepare(activity, action, goal, host.predict)
    updated = core(prepared, arrived)
    candidate = private_predictions(host, core, updated, "trained_activity", action[:, None])
    if not all(torch.isfinite(x).all() for x in (prediction, updated.context.current, candidate)):
        raise FloatingPointError("Nonfinite recorded-block preflight")
    reference_pixels = torch.as_tensor(task["rgb"][:1], device=initial.device).permute(0,3,1,2).float()/255
    mean = reference_pixels.new_tensor((.485,.456,.406))[None,:,None,None]
    std = reference_pixels.new_tensor((.229,.224,.225))[None,:,None,None]
    reference_pixels = (reference_pixels-mean)/std
    reference = host.model.rollout({"pixels":reference_pixels[None,None]},action[None,:,None],history_size=3)
    torch.testing.assert_close(prediction[0], reference["predicted_emb"][0,0,1:], atol=5e-6, rtol=1e-5)
    return dict(status="PASSED", interpreter=sys.executable, torch=torch.__version__,
                cuda_available=torch.cuda.is_available(), transformers=transformers.__version__,
                pygame=pygame.version.ver, pymunk=pymunk.version, environment_source=str(SWM / "envs/pusht/env.py"),
                model_device=str(initial.device), history_size=host.history_length, latent_dim=host.latent_dim,
                native_reference_max_abs_error=float((prediction[0]-reference["predicted_emb"][0,0,1:]).abs().max()),
                environment_actions_executed=0, cem_iterations_executed=0,
                records=records,
                rendering_note="Author setter advances physics one step; seven-D state omits block velocities and collision cache. Simulator observations use source renderer, and restored state/RGB drift is recorded. This is not an exact replay of the recorded state.")


@torch.no_grad()
def run_case(PushT, host, core, task, arm, replan_interval, output):
    folder = output / f"r{replan_interval:02d}_{arm}_episode{task['episode']:02d}"
    folder.mkdir()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    generator = torch.Generator(device="cpu").manual_seed(0)
    env, image = reset_task(PushT, task)
    goal_state, goal_rgb = task["state"][25], task["rgb"][-1]
    goal = host.encode_rgb(goal_rgb[None])
    observed = host.encode_rgb(image[None])
    state = core.start(observed, host.history_length) if arm == "trained_activity" else LatentContext.start(observed, host.history_length)
    Image.fromarray(goal_rgb).save(folder / "goal.png")
    Image.fromarray(image).save(folder / "raw_000.png")
    all_states, commands_log, success_log = [env._get_obs().copy()], [], []
    initial = success_record(env, goal_state, all_states[0])
    first_hit = 0 if initial["success"] else None
    warm = None
    rows = []
    replans = 0
    tick = time.perf_counter()
    try:
        with (folder / "BLOCKS.jsonl").open("x", encoding="utf-8") as journal:
            while len(commands_log) < 50:
                selected, candidates, costs = cem_plan(host, core, state, arm, goal, 5, generator, warm)
                np.savez_compressed(folder / f"search_{replans:02d}.npz", normalized_actions=candidates,
                                    native_costs=costs, selected_mean=selected.cpu().numpy())
                replans += 1
                execute_blocks = min(replan_interval//5, (50-len(commands_log))//5)
                for block_in_plan in range(execute_blocks):
                    action = selected[block_in_plan:block_in_plan+1]
                    # Even between replans, every actual block prepares and receives once.
                    prepared = core.prepare(state, action, goal, host.predict) if arm == "trained_activity" else None
                    commands = host.unpack_actions(action)[0].cpu().numpy()
                    for command in commands:
                        _, _, terminated, truncated, _ = env.step(command)
                        arrived_state = env._get_obs().copy()
                        assessment = success_record(env, goal_state, arrived_state)
                        if bool(terminated) != assessment["success"] or truncated:
                            raise AssertionError("Native environment termination disagrees with its goal predicate")
                        commands_log.append(command.copy()); all_states.append(arrived_state)
                        success_log.append(assessment["success"])
                        if assessment["success"] and first_hit is None:
                            first_hit = len(commands_log)
                    image = np.asarray(env.render(), dtype=np.uint8).copy()
                    observed = host.encode_rgb(image[None])
                    state = core(prepared, observed) if arm == "trained_activity" else state.commit(action, observed)
                    Image.fromarray(image).save(folder / f"raw_{len(commands_log):03d}.png")
                    row = dict(block=len(rows)+1, replan=replans, block_in_plan=block_in_plan+1,
                               raw_step=len(commands_log), **assessment,
                               ever_success=first_hit is not None, executed_normalized=action.cpu().tolist(),
                               work_rms=float(state.work.square().mean().sqrt()) if arm == "trained_activity" else None)
                    journal.write(json.dumps(row, allow_nan=False)+"\n"); journal.flush(); rows.append(row)
                    np.savez_compressed(folder / "ACTUAL_TRACE.npz", states=np.asarray(all_states),
                                        relative_commands=np.asarray(commands_log), raw_success=np.asarray(success_log))
                warm = selected[execute_blocks:].detach()
        expected_replans = (50+replan_interval-1)//replan_interval
        if replans != expected_replans or len(rows) != 10:
            raise AssertionError("Actual planning/reception clocks differ from the fixed protocol")
        result = dict(status="COMPLETED", arm=arm, episode=task["episode"], replan_interval_raw=replan_interval,
                      model_horizon=5, initial=initial, success=first_hit is not None,
                      first_success_raw_step=first_hit, final=assessment, actual_raw_steps=len(commands_log),
                      replans=replans, factual_receptions=len(rows), wall_s=time.perf_counter()-tick)
        json_write(folder / "RESULT.json", result)
        print(json.dumps(result), flush=True)
        return result
    except BaseException as exc:
        np.savez_compressed(folder / "PARTIAL_TRACE.npz", states=np.asarray(all_states),
                            relative_commands=np.asarray(commands_log), raw_success=np.asarray(success_log))
        json_write(folder / "FAILURE.json", dict(type=type(exc).__name__, message=str(exc),
                   actual_raw_steps=len(commands_log), traceback=traceback.format_exc()))
        raise
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=HERE.parent / "FINAL.pt")
    parser.add_argument("--output", type=Path, default=HERE / "evaluation")
    args = parser.parse_args()
    if args.run == args.check:
        parser.error("Choose exactly one of --check or --run")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75)
    PushT = load_environment_class()
    tasks = tasks_from_file()
    host, core = load_models(args.device, args.checkpoint)
    if args.check:
        record = check(PushT, tasks, host, core)
        json_write(HERE / f"PREFLIGHT_{args.device.upper()}.json", record)
        print(json.dumps(record), flush=True)
        return
    protocol = json.loads((HERE / "PROTOCOL.json").read_text(encoding="utf-8"))
    if not (HERE / "PREFLIGHT_CPU.json").is_file():
        raise FileNotFoundError("The source/model/environment CPU preflight is required")
    args.output.mkdir(parents=True, exist_ok=False)
    json_write(args.output / "PROTOCOL.json", dict(protocol, checkpoint=str(args.checkpoint), device=args.device,
                                                   interpreter=sys.executable))
    results = []
    try:
        for interval in protocol["replanning_raw_intervals"]:
            for task in tasks:
                for arm in protocol["arms"]:
                    results.append(run_case(PushT, host, core, task, arm, interval, args.output))
        json_write(args.output / "RESULT.json", dict(status="COMPLETED", results=results))
    except BaseException as exc:
        json_write(args.output / "FAILURE.json", dict(type=type(exc).__name__, message=str(exc),
                   completed=results, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
