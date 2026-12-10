"""Instrument the unchanged author AntMaze evaluation entry at100x90.

The original mode uses the first four official tasks. Repair IDs1–3 and held
IDs4–7 each execute one declared task in a fresh process and separate output.
Original World/Policy/Solver, default single-task chunks, seed and setup rules,
MATH attention and real350-control activities remain the consumer path.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ["MUJOCO_GL"] = "glfw"
from general_jepa.ant_standard_activity_data import CODE, RUNTIME, TASKS, check_resources, planner_config, write_json

sys.path[:0] = [str(RUNTIME), str(CODE / "h_jepa"), str(CODE)]
os.environ["HJEPA_HOME"] = str(RUNTIME.parent / "benchmark_assets/hjepa")

import numpy as np
import torch
from omegaconf import OmegaConf
import planning_eval as author
from replay_candidate import integration_state
from stable_worldmodel.world import _find_env_method

OUTPUT = Path(__file__).resolve().parent / "results/ant_author_default_20261210"


def rgb_evidence(value, label, *, prepared=False):
    """Reject the observed renderer failure before a native optimization call."""
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if prepared:
        if value.shape[-3:] != (3, 64, 64) or not np.isfinite(value).all():
            raise ValueError(f"Invalid prepared Ant RGB: {label}")
        value = np.moveaxis(value, -3, -1)
        value = np.rint((value * np.asarray((.229, .224, .225)) +
                         np.asarray((.485, .456, .406))) * 255).clip(0, 255).astype(np.uint8)
    if value.shape[-3:] != (64, 64, 3) or value.dtype != np.uint8:
        raise ValueError(f"Expected raw uint8 Ant RGB: {label}")
    if not np.any(value) or np.ptp(value) == 0:
        raise ValueError(f"Invalid black/uniform renderer frame: {label}")
    return dict(minimum=int(value.min()), maximum=int(value.max()), mean=float(value.mean()),
                nonzero_channels=int(np.count_nonzero(value)), channels=int(value.size))


def serial(value):
    if torch.is_tensor(value):
        return serial(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, np.generic):
        return serial(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): serial(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(item) for item in value]
    return value


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, serial(value))
    temporary.replace(path)


def assemble_valid_capacity():
    """Independently join valid original ID0 and the three isolated repairs."""
    from stable_worldmodel.solver.solver import get_planning_horizon

    rows = []
    for source in range(4):
        folder = OUTPUT if source == 0 else OUTPUT / "isolated_repairs" / f"task{source}"
        summary_path = folder / "tasks" / f"task{source}.json"
        summary = json.loads(summary_path.read_text())
        trace = torch.load(summary_path.with_suffix(".pt"), map_location="cpu", weights_only=False)
        original = (trace if source == 0 else torch.load(OUTPUT / "tasks" / f"task{source}.pt",
                                                       map_location="cpu", weights_only=False))
        initial = trace["initial"]
        np.testing.assert_array_equal(initial["integration_state"], original["initial"]["integration_state"])
        np.testing.assert_array_equal(initial["goal_xy"], original["initial"]["goal_xy"])
        if int(initial["solver_seed"]) != 42 + source:
            raise ValueError("A repaired task changed its original native sampler stream")
        goal_body_difference = float(np.abs(np.asarray(initial["public_info"]["goal_proprio"]) -
                                             np.asarray(original["initial"]["public_info"]["goal_proprio"])).max())
        np.testing.assert_allclose(initial["public_info"]["goal_proprio"],
                                   original["initial"]["public_info"]["goal_proprio"], rtol=1e-6, atol=1e-6)
        for key in ("pixels", "goal"):
            rgb_evidence(initial["public_info"][key], f"task{source}/initial/{key}", prepared=True)
        for plan in trace["plans"]:
            for key in ("pixels", "goal"):
                rgb_evidence(plan["public_info"][key], f"task{source}/raw{plan['raw']}/{key}", prepared=True)
            record = plan["native_record"]
            expected = get_planning_horizon(configured_horizon=23, replanning_interval=10,
                                             steps_taken=plan["raw"], eval_budget=350)
            if (record["num_samples"] != 100 or record["horizon"] != expected
                    or not all(1 <= value <= 90 for value in record["n_iters"])):
                raise ValueError("A capacity task departed from its frozen native planning budget")
        for fact in trace["facts"]:
            rgb_evidence(fact["pixels"], f"task{source}/actual/raw{fact['raw']}")
        if (len(trace["plans"]) != 37 or [fact["raw"] for fact in trace["facts"]] != list(range(5, 351, 5))
                or len(trace["xy"]) != 350 or len(trace["actions"]) != 350):
            raise ValueError("A capacity task lacks the complete native planning/interaction clock")
        distances = np.linalg.norm(np.asarray(trace["xy"]) - initial["goal_xy"], axis=-1)
        flags = distances <= 1.
        np.testing.assert_array_equal(flags, trace["success"])
        positive = np.flatnonzero(flags)
        first = int(positive[0] + 1) if len(positive) else -1
        if bool(flags.any()) != summary["success"] or first != summary["first_hit_raw"]:
            raise ValueError("A nominal result disagrees with its complete actual goal-distance trace")
        rows.append(dict(source=source, success=bool(flags.any()), first_hit_raw=first,
                         minimum_goal_distance=float(distances.min()), final_goal_distance=float(distances[-1]),
                         seconds=summary["seconds"], solver_seed=int(initial["solver_seed"]),
                         valid_planning_rgb=37, valid_actual_rgb=70, raw_controls=350,
                         exact_recorded_initial_state_and_goal=True, goal_proprio_max_abs_difference=goal_body_difference,
                         independently_checked_success=True, summary=str(summary_path), trace=str(summary_path.with_suffix(".pt"))))
        del trace, original
    result = dict(schema="ant_author_default_valid_capacity_v1", tasks=rows,
                  successes=sum(row["success"] for row in rows), total=4,
                  source_rule="original validID0 plus same-ID isolated visual repairs1,2,3",
                  excluded_original_records={str(source): "all-zero actual RGB and normalized-black planning frames"
                                             for source in (1, 2, 3)},
                  branches_started=False, model_parameter_updates=0)
    save_json(OUTPUT / "VALID_CAPACITY.json", result)
    print(json.dumps(serial(result)), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--repair-task", type=int, choices=(1, 2, 3),
                           help="Run exactly one invalid original task in this fresh process")
    selection.add_argument("--held-task", type=int, choices=(4, 5, 6, 7),
                           help="Run one declared held task with fresh original neutral setup")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    repair = args.repair_task
    held = args.held_task
    single_task = repair if repair is not None else held
    default_output = (OUTPUT if single_task is None else OUTPUT / (
        "isolated_repairs" if repair is not None else "held_nominal") / f"task{single_task}")
    output = args.output or default_output
    if (output / "RESULT.json").exists() or (output / "PROTOCOL.json").exists():
        raise FileExistsError(f"Preserve recorded run; choose a new output directory: {output}")
    if single_task is not None and output.resolve() == OUTPUT.resolve():
        raise ValueError("An isolated task must not overwrite the original four-task run")
    snapshot_path = None if repair is None else OUTPUT / "tasks" / f"task{repair}.pt"
    snapshot = None if snapshot_path is None else torch.load(snapshot_path, map_location="cpu", weights_only=False)
    output.mkdir(parents=True, exist_ok=True)
    for folder in ("tasks", "partial"):
        (output / folder).mkdir(exist_ok=True)
    cfg = author.load_eval_config("ant_flat")
    cfg.cache_dir = os.environ["HJEPA_HOME"]
    cfg.policy = str(RUNTIME.parent / "benchmark_assets/hjepa/ckpts/ant/ant_lewm/seed42/ant_lewm_object.ckpt")
    cfg.load_eval_trajs_path = str(TASKS)
    cfg.eval.num_eval = 4 if single_task is None else 1
    cfg.seed = 42 if single_task is None else 42 + single_task
    task_ids = list(range(4)) if single_task is None else [single_task]
    frozen = dict(schema="ant_author_default_feasibility_v1", tasks=task_ids,
                  entry="unchanged planning_eval.run_planning_eval, defaultchunk1",
                  task_pack=str(TASKS), author_config=str(CODE / "h_jepa/config/eval/ant_flat.yaml"),
                  planner=planner_config("author_default"), solver_seed_by_task={str(i): 42 + i for i in task_ids},
                  environment_seed="original task seed when present; no seed field in supplied taskpack means reset(None)",
                  environment_action_sampler_seed="unchanged author behavior: not additionally seeded",
                  setup="author World.evaluate_from_dataset xy_neutral start andgoal, all original variations/callables",
                  activity="raw0..350 original World, cumulative terminated/1m post-control success; keep after firsthit",
                  physics="unchanged published Ant medium/stitch64x64, original terminate_at_goalTrue",
                  windows_runtime="MUJOCO_GL=glfw before imports; original MATH attention",
                  phase=("one held nominal activity" if held is not None else
                         "one isolated visual repair" if repair is not None else "four normal activities") +
                        "; no branches or parameter training",
                  progress="actual original optimizer iteration, per-solve GPU/wall timing, per-step physical trace",
                  visual_validation="raw initial/current/goal and every prepared solve RGB must be nonblack before native optimization",
                  isolated_repair=repair is not None,
                  isolated_held=held is not None,
                  declared_split="dev" if held is not None else "fit_pilot",
                  recorded_setup=None if snapshot_path is None else str(snapshot_path),
                  repair_rule="one official task per fresh process; restore recorded integration state/goal and redraw with native GLFW" if repair is not None else None)
    protocol_path = output / "PROTOCOL.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != frozen:
            raise ValueError("Existing author feasibility protocol differs; preserve prior outcomes")
    else:
        save_json(protocol_path, frozen)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    # The author model's weights are fixed; only native candidate actions optimize.
    from ant_host import AntHost
    host = AntHost("cuda")
    original_world = author.swm.World
    completed = []

    class LoggedWorld(original_world):
        def _apply_xy_neutral_eval_state(self, init_step, goal_step, start_state_mode, goal_state_mode):
            if snapshot is None:
                return super()._apply_xy_neutral_eval_state(init_step, goal_step, start_state_mode, goal_state_mode)
            from general_jepa.ant_activity_tree_data import restore

            env = self.envs.unwrapped.envs[0].unwrapped
            original = snapshot["initial"]
            state, target = original["integration_state"], np.asarray(original["goal_xy"]).copy()
            env.cur_goal_xy = target.copy()
            restore(env, state)
            current_qpos, current_qvel = env.data.qpos.copy(), env.data.qvel.copy()
            # The former logger captured already normalized goal_proprio.
            # Invert the original scaler, then redraw that legitimate goal pose.
            normalized = np.asarray(original["public_info"]["goal_proprio"]).reshape(1, -1).copy()
            raw_body = self.policy.process["goal_proprio"].inverse_transform(normalized.copy())[0]
            if raw_body.shape != (env.model.nq + env.model.nv - 2,):
                raise ValueError("Recorded goal cannot reconstruct the original native Ant pose")
            goal_qpos = np.concatenate((target, raw_body[:env.model.nq - 2])).astype(np.float64)
            goal_qvel = raw_body[env.model.nq - 2:].astype(np.float64)
            env.set_state(goal_qpos, goal_qvel)
            goal_rgb = env.get_ob(ob_type="pixels").copy()
            goal_check = rgb_evidence(goal_rgb, f"repair{repair}/initial_goal")
            restore(env, state)
            current_rgb = env.get_ob(ob_type="pixels").copy()
            current_check = rgb_evidence(current_rgb, f"repair{repair}/initial_current")
            np.testing.assert_array_equal(integration_state(env), state)
            roundtrip = self.policy.process["goal_proprio"].transform(raw_body[None].copy())
            np.testing.assert_allclose(roundtrip, normalized, rtol=1e-6, atol=1e-6)
            self._write_neutral_step_info(init_step, 0, dict(
                xy=current_qpos[:2], qpos=current_qpos, qvel=current_qvel, pixels=current_rgb,
                proprio=np.concatenate((current_qpos, current_qvel)).astype(np.float32)), "")
            self._write_neutral_step_info(goal_step, 0, dict(
                xy=target, qpos=goal_qpos, qvel=goal_qvel, pixels=goal_rgb,
                proprio=np.concatenate((goal_qpos, goal_qvel)).astype(np.float32)), "goal_")
            self.repair_setup = dict(source=repair, exact_original_integration_state=True,
                                     original_goal_xy=target, current_rgb=current_check, goal_rgb=goal_check,
                                     goal_proprio_roundtrip_max_abs=float(np.abs(roundtrip - normalized).max()))

        def evaluate_from_dataset(self, *args, **kwargs):
            payload = kwargs["load_eval_trajs_path"]
            self.task_id = int(payload["episodes_idx"][0])
            if single_task is not None and (self.task_id != single_task or completed):
                raise ValueError("An isolated process may execute only its one declared original task")
            self.started = time.perf_counter()
            self.raw_count, self.first_hit = 0, -1
            self.plans, self.facts, self.actions, self.positions, self.successes = [], [], [], [], []
            self.rgb_checks = []
            self.last_action, self.initial = None, None
            self.original_seeds = payload["data"][0].get("seed")
            self.physical = self.envs.unwrapped.envs[0].unwrapped
            self.task_file = output / "tasks" / f"task{self.task_id}.pt"
            self.partial_file = output / "partial" / f"task{self.task_id}.pt"
            self.step_stream = (output / "tasks" / f"task{self.task_id}_steps.jsonl").open("x", encoding="utf-8")
            self.solve_stream = (output / "tasks" / f"task{self.task_id}_solves.jsonl").open("x", encoding="utf-8")
            solver, policy = self.policy.solver, self.policy
            native_solve, native_action = solver.solve, policy.get_action

            def save_partial():
                record = dict(source=self.task_id, initial=self.initial, facts=self.facts,
                              actions=np.asarray(self.actions), xy=np.asarray(self.positions),
                              success=np.asarray(self.successes), plans=self.plans)
                temporary = self.partial_file.with_suffix(".pt.tmp")
                torch.save(record, temporary)
                temporary.replace(self.partial_file)

            def logged_solve(info, *solve_args, **solve_kwargs):
                raw = int(policy._steps_taken)
                visual = dict(raw=raw, current=rgb_evidence(info["pixels"], f"task{self.task_id}/raw{raw}/prepared_current", prepared=True),
                              goal=rgb_evidence(info["goal"], f"task{self.task_id}/raw{raw}/prepared_goal", prepared=True))
                self.rgb_checks.append(visual)
                if int(solver.torch_gen.initial_seed()) != 42 + self.task_id:
                    raise ValueError("Original task ID and native chunk sampler seed disagree")
                if self.initial is None:
                    self.initial = dict(integration_state=integration_state(self.physical),
                                        public_info={k: np.asarray(v).copy() for k, v in self.infos.items()
                                                     if k in {"pixels", "proprio", "goal", "goal_proprio", "xy", "goal_xy", "qpos", "qvel"}},
                                        goal_xy=np.asarray(self.physical.cur_goal_xy).copy(),
                                        solver_seed=int(solver.torch_gen.initial_seed()), environment_seed=serial(self.original_seeds),
                                        repair_setup=getattr(self, "repair_setup", None))
                    save_partial()
                started = time.perf_counter()
                gpu_start, gpu_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                gpu_start.record()
                native_cost = solver.model.get_cost
                iteration, final = 0, {}
                def logged_cost(*cost_args, **cost_kwargs):
                    nonlocal iteration
                    value = native_cost(*cost_args, **cost_kwargs)
                    if torch.is_grad_enabled():
                        iteration += 1
                        if iteration == 1 or iteration % 10 == 0:
                            progress = dict(event="optimizer", task=self.task_id, raw=raw,
                                            iteration=iteration, configured90=True, samples=solver.num_samples,
                                            minimum_cost=float(value.detach().min()), seconds=time.perf_counter() - started,
                                            resource=check_resources())
                            save_json(output / "PROGRESS.json", progress)
                            print(json.dumps(progress), flush=True)
                    else:
                        final["costs"] = value.detach().cpu()
                    return value
                solver.model.get_cost = logged_cost
                before = integration_state(self.physical)
                sampler_before = solver.torch_gen.get_state().cpu()
                try:
                    result = native_solve(info, *solve_args, **solve_kwargs)
                finally:
                    solver.model.get_cost = native_cost
                gpu_end.record()
                gpu_end.synchronize()
                np.testing.assert_array_equal(before, integration_state(self.physical))
                plan = dict(raw=raw, integration_state=before, sampler_before=sampler_before,
                            sampler_after=solver.torch_gen.get_state().cpu(),
                            optimized_bank=solver.init.detach().cpu(), final_costs=final["costs"],
                            selected=result["actions"].detach().cpu(), native_record=solver.solve_records[-1],
                            wall_seconds=time.perf_counter() - started, gpu_milliseconds=gpu_start.elapsed_time(gpu_end),
                            rgb_validation=visual, public_info={k: np.asarray(v).copy() for k, v in self.infos.items()
                                         if k in {"pixels", "proprio", "goal", "goal_proprio", "xy", "goal_xy"}})
                self.plans.append(plan)
                item = dict(event="solve", task=self.task_id, raw=raw, seconds=plan["wall_seconds"],
                            gpu_milliseconds=plan["gpu_milliseconds"], native_record=plan["native_record"],
                            resource=check_resources(), rgb_validation=visual)
                self.solve_stream.write(json.dumps(serial(item)) + "\n")
                self.solve_stream.flush()
                print(json.dumps(serial(item)), flush=True)
                save_partial()
                return result

            def logged_action(*action_args, **action_kwargs):
                value = native_action(*action_args, **action_kwargs)
                self.last_action = np.asarray(value).copy()[0]
                return value
            solver.solve, policy.get_action = logged_solve, logged_action
            try:
                metrics = super().evaluate_from_dataset(*args, **kwargs)
                self.save_trace()
                positive = np.flatnonzero(self.successes)
                distances = np.linalg.norm(np.asarray(self.positions) - self.initial["goal_xy"], axis=-1)
                np.testing.assert_array_equal(np.asarray(self.successes), distances <= 1.)
                summary = dict(source=self.task_id, success=bool(len(positive)),
                               first_hit_raw=int(positive[0] + 1) if len(positive) else -1,
                               raw_controls=self.raw_count, solves=len(self.plans),
                               seconds=time.perf_counter() - self.started, original_metrics=metrics,
                               resource=check_resources(), peak_cuda_reserved=torch.cuda.max_memory_reserved(),
                               visual_valid=True, validated_solves=len(self.rgb_checks),
                               minimum_goal_distance=float(distances.min()), final_goal_distance=float(distances[-1]),
                               independent_goal_distance_flags_exact=True)
                save_json(output / "tasks" / f"task{self.task_id}.json", summary)
                completed.append(summary)
                save_json(output / "RESULT.json", dict(status="running", tasks=completed))
                print(json.dumps(serial(dict(event="task_done", **summary))), flush=True)
                return metrics
            except BaseException as error:
                save_partial()
                save_json(output / "FAILURE.json", dict(task=self.task_id, raw=self.raw_count,
                          error=type(error).__name__, message=str(error), traceback=traceback.format_exc(),
                          resource=check_resources()))
                raise
            finally:
                solver.solve, policy.get_action = native_solve, native_action
                self.step_stream.close()
                self.solve_stream.close()

        def save_trace(self):
            record = dict(source=self.task_id, initial=self.initial, facts=self.facts,
                          actions=np.asarray(self.actions), xy=np.asarray(self.positions),
                          success=np.asarray(self.successes), plans=self.plans)
            temporary = self.task_file.with_suffix(".pt.tmp")
            torch.save(record, temporary)
            temporary.replace(self.task_file)

        def step(self):
            if self.raw_count == 0 and snapshot is not None:
                from general_jepa.ant_activity_tree_data import restore

                restore(self.physical, snapshot["initial"]["integration_state"])
                self.physical.cur_goal_xy = np.asarray(snapshot["initial"]["goal_xy"]).copy()
            rgb_evidence(self.infos["pixels"], f"task{self.task_id}/raw{self.raw_count}/actual_current")
            rgb_evidence(self.infos["goal"], f"task{self.task_id}/raw{self.raw_count}/actual_goal")
            super().step()
            self.raw_count += 1
            xy = np.asarray(self.physical.get_xy()).copy()
            goal = np.asarray(self.physical.cur_goal_xy)
            hit = bool(np.linalg.norm(xy - goal) <= 1.)
            observed_hit = bool(np.asarray(self.infos["success"]).reshape(-1)[0])
            rgb_evidence(self.infos["pixels"], f"task{self.task_id}/raw{self.raw_count}/actual_returned")
            if hit != observed_hit:
                raise AssertionError("Native returned success disagrees with actual XY")
            self.actions.append(self.last_action)
            self.positions.append(xy)
            self.successes.append(hit)
            if self.raw_count % 5 == 0:
                self.facts.append(dict(raw=self.raw_count, integration_state=integration_state(self.physical),
                                       pixels=np.asarray(self.infos["pixels"]).copy(),
                                       proprio=np.asarray(self.infos["proprio"]).copy()))
            item = dict(raw=self.raw_count, xy=xy.tolist(), success=hit,
                        terminated=bool(self.terminateds[0]), truncated=bool(self.truncateds[0]))
            self.step_stream.write(json.dumps(item) + "\n")
            self.step_stream.flush()
            if hit and self.first_hit < 0:
                self.first_hit = self.raw_count
                self.save_trace()
                item.update(event="FIRST_SUCCESS", task=self.task_id, seconds=time.perf_counter() - self.started)
                save_json(output / f"FIRST_SUCCESS_TASK{self.task_id}.json", item)
                print(json.dumps(item), flush=True)

    author.swm.World = LoggedWorld
    original_load = torch.load
    if single_task is not None:
        def isolated_task_load(path, *positional, **keywords):
            if isinstance(path, (str, Path)) and Path(path).resolve() == TASKS.resolve():
                keywords.update(mmap=True, map_location="cpu")
                payload = original_load(path, *positional, **keywords)
                return dict(payload, data=[dict(payload["data"][single_task])], episodes_idx=[single_task])
            return original_load(path, *positional, **keywords)
        torch.load = isolated_task_load
    began = time.perf_counter()
    try:
        metrics = author.run_planning_eval(cfg, model=host.model, results_dir=output / "author")
        if any(parameter.grad is not None for parameter in host.model.parameters()):
            raise AssertionError("Frozen author model acquired gradients")
        save_json(output / "RESULT.json", dict(status="complete", tasks=completed, metrics=metrics,
                                                seconds=time.perf_counter() - began, optimizer_model_steps=0))
    finally:
        author.swm.World = original_world
        torch.load = original_load


if __name__ == "__main__":
    main()
