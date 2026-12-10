"""Normal AntMaze activities and bounded real native decision trees.

Every activity uses the released task pack, xy-neutral setup, full fused goal,
and original adaptive planner. Full frozen-command probes ground candidate
scores; separate restored branches repeatedly replan through the real deadline.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import psutil
import torch

from general_jepa.ant_activity_tree_data import RUNTIME, planning_horizon, restore, run_controls

CODE = RUNTIME.parent / "benchmark_runtime/H-JEPA"
TASKS = CODE / "h_jepa/assets/eval_trajs/ant/expert_grid_d3_n50.pt"
OUTPUT = Path(__file__).resolve().parent / "results/ant_standard_activity_20261210"
AUTHOR_OUTPUT = Path(__file__).resolve().parent / "results/ant_author_activity_20261210"
AUTHOR_NOMINAL = Path(__file__).resolve().parent / "results/ant_author_default_20261210"
SPLIT = {"fit": list(range(8)), "dev": list(range(8, 12))}
ROOT_RAW, SECOND_RAW, DEADLINE, STRIDE, COMMIT = 230, 240, 350, 5, 2
SEED = 42


def planner_config(budget="local_16x5"):
    """Named native budgets verified against the respective author YAML."""
    choices = {"local_16x5": (16, 5, "host", .3),
               "author_default": (100, 90, "native_contiguous", .3),
               "fourroom_author_default": (200, 90, "native_contiguous", .1)}
    if budget not in choices:
        raise ValueError("Unknown native planner budget")
    samples, steps, layout, rate = choices[budget]
    return dict(budget=budget, num_samples=samples, n_steps=steps, optimizer="AdamW", lr=rate,
                var_scale=1., action_noise=0., seed=42, native_history=1, device="cuda",
                visual_layout=layout, attention="math", min_its=30, early_stop_patience=5,
                early_stop_rel_delta=.01)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def protocol(case="late230"):
    if case == "ant_author230":
        split = {"fit": [0, 1, 2, 3], "dev": [4, 5, 6, 7]}
        return dict(schema="ant_standard_closedloop_tree_v1", task="ant", cohort=case, protocol_case=case,
                    source_split=split, fit_sources=split["fit"], dev_sources=split["dev"],
                    task_pack=str(TASKS), seed=42, solver_seed_by_task={str(i): 42 + i for i in range(8)},
                    env_reset_seed=None, sensor_dim=384, visual_dim=256, latent_dim=384, action_dim=40,
                    planner=planner_config("author_default"), query_raw=230, decision_raw=[230, 240],
                    deadline_raw=350, stride=5, commit_raw=10, horizon=23, cost_last_n=2, decisions=2, menu_size=2,
                    actual_horizon_by_raw={"230": 6, "240": 6}, hindsight_goal=False,
                    stage_order="all fit0..3 first; dev4..7 only if at least2 independent fit sources have mixed actual leaves",
                    dev_gate=dict(minimum_independent_mixed_fit_sources=2, otherwise="dev unrun; no Ant expansion"),
                    source_rule="entire fixed valid pilot0..3 fit; original independent official4..7 dev; no replacements",
                    candidate_definition="first2 native final-bank ranks whose actuator-clamped first10 controls differ",
                    grounding="full original candidate commands on exact physical root; separate actual commit/replan path",
                    continuation="unchanged native100sample/max90 replan policy through350; no fixed-control tail",
                    reuse="visual-valid nominal facts/banks/sampler; nominal branch reused only at exact state and RNG equality",
                    goal="same originally declared full384 fused goal from original prepared RGB/proprio; no hindsight",
                    visual_validation="nonblack raw RGB and original CPU per-image formatting before GPU",
                    success="any actual post-control XY<=1m raw1..350; raw0 excluded; cumulative hit retained",
                    all_assigned_results_retained=True)
    if case == "late230":
        split, roots = SPLIT, [230, 240]
    elif case == "early130":
        split, roots = {"fit": list(range(12, 26)), "dev": list(range(26, 32))}, [130, 140]
    else:
        raise ValueError("Unknown predefined standard activity protocol")
    return dict(schema="ant_standard_closedloop_tree_v1", task="ant", protocol_case=case, source_split=split,
                fit_sources=split["fit"], dev_sources=split["dev"], task_pack=str(TASKS),
                seed=SEED, query_raw=roots[0], decision_raw=roots,
                deadline_raw=DEADLINE, stride=STRIDE, commit_raw=STRIDE * COMMIT,
                horizon=23, cost_last_n=2, decisions=2, menu_size=2,
                original_task_ids=split["fit"] + split["dev"],
                source_rule="contiguous predefined official IDs; no outcome replacement",
                goal="original task endpoint XY, released five-control xy_neutral RGB/proprio full384 goal",
                setup="original AntMazeEnv.reset42, action_space.seed42, settled_info_from_xy start then goal, set_state and set_navigation_goal",
                planner=dict(num_samples=16, n_steps=5, optimizer="AdamW", lr=.3, var_scale=1.,
                             action_noise=0., seed=42, native_history=1, device="cuda"),
                warm_start="published WorldModelPolicy passes init_action=None on every call; persistent sampler RNG",
                candidate_definition="lowest and next lowest exact-distinct optimized sample from same original solve",
                score="native SUM squared full384 error at min(2,H) final predicted blocks",
                candidate_grounding="separate exact-state full5H frozen-command physical probe, then restore for actual commit",
                branch_roots=f"raw{roots[0]} and{roots[1]} only if no prior post-control hit; keep all flat menus and all assigned tasks",
                closedloop_tail="same frozen original16sample5iter native planner repeatedly reselects after min(2,H) commitments until350",
                success="any actual post-control XY distance<=1m in raw1..350, raw0 excluded",
                after_success="continue diagnostic physical controller to350, retain cumulative hit; no autoreset",
                counterfactual_sampler="snapshot after parent solve, restore same sampler state for sibling continuations",
                limits=dict(cuda_reserved_gib=6., min_available_ram_mib=512, cpu_threads=2),
                scope="bounded normal-task learning data, not official50-task benchmark score")


def check_resources():
    available = psutil.virtual_memory().available
    return dict(rss_bytes=psutil.Process().memory_info().rss, available_ram_bytes=available,
                cuda_allocated_bytes=torch.cuda.memory_allocated(),
                cuda_reserved_bytes=torch.cuda.memory_reserved())


def setup_task(task, seed=SEED):
    """Return (wrapper, physical env, goal record, setup audit), official modes."""
    from stable_worldmodel.envs.ogbench.antmaze_env import AntMazeEnv
    from collect_activity_support import observe
    from replay_candidate import integration_state

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    wrapper = AntMazeEnv(maze_type="medium", dataset_type="stitch", ob_type="pixels",
                         width=64, height=64, camera_name="back", render_mode=None,
                         terminate_at_goal=False)
    wrapper.action_space.seed(seed)
    wrapper.reset(seed=int(seed))
    start_xy = np.asarray(task["xy"][0], dtype=np.float64)
    target_xy = np.asarray(task["xy"][-1], dtype=np.float64)
    # Original evaluator performs these in this order using one seeded sampler.
    start = wrapper.settled_info_from_xy(start_xy, render_pixels=True)
    target = wrapper.settled_info_from_xy(target_xy, render_pixels=True)
    env = wrapper.env
    env.set_state(start["qpos"], start["qvel"])
    wrapper.set_navigation_goal(goal_xy=target["xy"])
    goal = dict(pixels=np.asarray(target["pixels"]).copy(),
                proprio=np.concatenate((target["qpos"][2:], target["qvel"])).astype(np.float32),
                xy=np.asarray(target["xy"]).copy())
    env._ob_type, env._goal_tol = "states", 1.
    rgb, body = observe(env)
    return wrapper, env, goal, dict(original_start_xy=start_xy.tolist(), original_goal_xy=target_xy.tolist(),
                                  actual_start_xy=np.asarray(env.get_xy()).tolist(),
                                  declared_goal_xy=goal["xy"].tolist(), settle_controls=10,
                                  initial_state=integration_state(env), initial_pixels=rgb, initial_proprio=body)


@torch.no_grad()
def encode(host, pixels, proprio=None, *, visual_layout="host"):
    shape = pixels.shape[:-3]
    images = pixels.reshape(-1, *pixels.shape[-3:])
    body = None if proprio is None else proprio.reshape(-1, 27)
    if visual_layout not in {"host", "native_contiguous"}:
        raise ValueError("Unknown native visual layout")
    pieces = []
    for i in range(0, len(images), 16):
        if visual_layout == "host":
            value = (host.encode_rgb(images[i:i + 16]) if body is None else
                     host.encode_rgb(images[i:i + 16], body[i:i + 16])[0])
        else:
            image_input = native_pixels(host, images[i:i + 16])
            info = dict(pixels=image_input.contiguous()[:, None])
            if body is not None:
                info["proprio"] = host.normalize_proprio(body[i:i + 16])[:, None]
            value = host.model.encode(info)["embed_0"][:, 0]
        pieces.append(value.cpu())
    return torch.cat(pieces).reshape(*shape, host.latent_dim)


def native_pixels(host, images):
    """Original BasePolicy per-image CPU formatting, stack, then model device."""
    from torchvision import tv_tensors
    if any(not np.asarray(image).any() for image in images):
        raise ValueError("All-black native RGB: stop before model inference and repair rendering")
    transform = host.transform if hasattr(host, "transform") else host.image_transform
    frames = [transform(tv_tensors.Image(torch.as_tensor(image).permute(2, 0, 1))) for image in images]
    return torch.stack(frames).contiguous().to(host.device)


ACTIVITY_RANKS = (0, 1, 3, 7, 15, 31, 63, 127)


def activity_bank_indices(scores, commands):
    """Keep the best-scoring representative of each clipped commitment."""
    if (scores.ndim != 1 or len(scores) == 0 or commands.ndim != 3
            or len(commands) != len(scores) or not bool(torch.isfinite(scores).all())
            or not np.isfinite(commands).all()):
        raise ValueError("Expected finite native scores and commands for the whole optimized bank")
    order = scores.argsort(stable=True).cpu().numpy()
    commitments = np.clip(commands[order, :10], -1, 1).reshape(len(order), -1)
    _, first = np.unique(commitments, axis=0, return_index=True)
    pool = order[np.sort(first)].tolist()
    ranks = [rank for rank in ACTIVITY_RANKS if rank < len(pool)]
    return [pool[rank] for rank in ranks], pool, ranks


class NativePlanner:
    """Original solver, persistent RNG, optional alternative cost-compatible model."""
    def __init__(self, host, model=None, seed=SEED, verify_final_cost=False,
                 budget="local_16x5", progress_hook=None):
        import gymnasium as gym
        from sklearn.preprocessing import StandardScaler
        from stable_worldmodel.policy import PlanConfig
        from stable_worldmodel.solver import GradientSolver

        self.host = host
        self.model = host.model if model is None else model
        self.config = planner_config(budget)
        self.fourroom = budget == "fourroom_author_default"
        self.deadline = 210 if self.fourroom else DEADLINE
        self.raw_action_dim = int(host.action_mean.numel())
        self.progress_hook = progress_hook
        self.solver = GradientSolver(self.model, n_steps=self.config["n_steps"],
                                     num_samples=self.config["num_samples"], batch_size=1,
                                     device=host.device, seed=seed, optimizer_cls=torch.optim.AdamW,
                                     optimizer_kwargs={"lr": self.config["lr"]})
        self.solver.configure(action_space=gym.spaces.Box(-1., 1., shape=(1, self.raw_action_dim), dtype=np.float32),
                              n_envs=1, config=PlanConfig(horizon=23, receding_horizon=2,
                                                        action_block=5, cost_last_n=2))
        self.scaler = StandardScaler()
        self.scaler.mean_ = host.action_mean.cpu().numpy()
        self.scaler.scale_ = host.action_std.cpu().numpy()
        if self.fourroom:
            from fourroom_host import ASSETS
            stats = torch.load(ASSETS / "normalizer.pt", map_location="cpu", weights_only=False)["stats"]["action"]
            self.scaler.mean_ = np.asarray(stats["mean"], dtype=np.float64).reshape(-1)
            self.scaler.scale_ = np.asarray(stats["std"], dtype=np.float64).reshape(-1)
        self.records = []
        self.verify_final_cost = verify_final_cost

    def rng_state(self):
        return self.solver.torch_gen.get_state().clone()

    def set_rng_state(self, state):
        self.solver.torch_gen.set_state(state)

    def pack_controls(self, raw):
        normalized = self.scaler.transform(np.asarray(raw, dtype=np.float32).reshape(-1, self.raw_action_dim).copy())
        return torch.from_numpy(normalized.reshape(-1, STRIDE * self.raw_action_dim))

    def solve(self, pixels, proprio, goal, raw, menu_size=1, distinct_commit=False, portfolio=None):
        host = self.host
        resource = check_resources()
        with torch.no_grad():
            current = encode(host, pixels[None], None if self.fourroom else proprio[None], visual_layout=self.config["visual_layout"]).to(host.device)
            target = goal_latent(host, goal, self.config["visual_layout"])[None].to(host.device)
            processor = host.rgb_pixels if self.fourroom else host.preprocess_rgb
            if self.config["visual_layout"] == "native_contiguous":
                current_pixels, goal_pixels = native_pixels(host, pixels[None]), native_pixels(host, goal["pixels"][None])
            else:
                current_pixels, goal_pixels = processor(pixels[None]), processor(goal["pixels"][None])
            info = dict(pixels=current_pixels[:, None],
                        goal=goal_pixels[:, None],
                        embed_0=current[:, None], goal_embed_0=target[:, None], cost_last_n=2)
            if not self.fourroom:
                info.update(proprio=host.normalize_proprio(proprio[None])[:, None],
                            goal_proprio=(torch.as_tensor(goal["prepared_proprio"], device=host.device).reshape(1, 1, 27)
                                          if "prepared_proprio" in goal else host.normalize_proprio(goal["proprio"][None])[:, None]))
        from stable_worldmodel.solver.solver import get_planning_horizon
        horizon = get_planning_horizon(configured_horizon=23, replanning_interval=10,
                                       steps_taken=raw, eval_budget=self.deadline)
        sampler_before = self.rng_state() if portfolio is not None else None
        began = time.perf_counter()
        native_cost, captured = self.model.get_cost, {}
        iterations = 0
        gpu_start = torch.cuda.Event(enable_timing=True) if host.device.type == "cuda" else None
        gpu_end = torch.cuda.Event(enable_timing=True) if gpu_start is not None else None
        if gpu_start is not None:
            gpu_start.record()
        def observe_cost(*arguments, **keywords):
            nonlocal iterations
            value = native_cost(*arguments, **keywords)
            # The native solver's final no-grad bank evaluation follows all
            # gradient steps. Capturing it avoids a second scoring forward.
            if not torch.is_grad_enabled():
                captured["final_costs"] = value.detach().clone()
                if portfolio == "activity_ranked" and self.model is host.model:
                    captured["native_predictions"] = arguments[0]["predicted_embed_0"][0, :, 1:].detach()
            else:
                iterations += 1
                if self.progress_hook is not None and (iterations == 1 or iterations % 10 == 0):
                    self.progress_hook(dict(event="solver_progress", raw=int(raw), horizon=horizon,
                                            iteration=iterations, configured_iterations=self.config["n_steps"],
                                            samples=self.config["num_samples"],
                                            minimum_cost=float(value.detach().min()),
                                            seconds=time.perf_counter() - began, resource=check_resources()))
            return value
        self.model.get_cost = observe_cost
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                output = self.solver.solve(info, steps_taken=raw, eval_budget=self.deadline)
        finally:
            self.model.get_cost = native_cost
        if gpu_end is not None:
            gpu_end.record()
            gpu_end.synchronize()
        # Solver.init is the optimized full sample bank, copied back by native solve.
        bank = self.solver.init.detach()
        scores = captured["final_costs"][0]
        final_cost_max_abs = None
        if self.verify_final_cost:
            with torch.no_grad():
                expanded = self.solver._expand_info_dict_for_samples(info, 0, 1, self.config["num_samples"])
                repeated_cost = native_cost(expanded, bank)[0]
            final_cost_max_abs = float((repeated_cost - scores).abs().max())
            torch.testing.assert_close(repeated_cost, scores, atol=0, rtol=0)
            self.verify_final_cost = False
        order = (scores.argsort(stable=True).tolist() if self.config["budget"] == "local_16x5" else
                 captured["final_costs"].argsort(dim=1)[0].tolist())
        raw_bank = self.scaler.inverse_transform(bank[0].cpu().numpy().reshape(-1, self.raw_action_dim).copy())
        raw_bank = raw_bank.reshape(self.config["num_samples"], -1, self.raw_action_dim)
        chosen, pool = [], []
        if portfolio == "activity_ranked":
            if not self.fourroom:
                raise ValueError("The full-activity portfolio uses the FourRoom native budget")
            chosen, pool, distinct_ranks = activity_bank_indices(scores, raw_bank)
            order = scores.argsort(stable=True).tolist()
        elif portfolio is not None:
            if portfolio != "net_top50" or not self.fourroom or menu_size != 2:
                raise ValueError("The frozen net_top50 portfolio applies only to binary FourRoom recovery menus")
            for index in order:
                effective = np.clip(raw_bank[index, :10], -1, 1)
                if not any(np.array_equal(effective, np.clip(raw_bank[prior, :10], -1, 1)) for prior in pool):
                    pool.append(index)
                if len(pool) == 50:
                    break
            chosen = pool[:1]
            if len(pool) > 1:
                root_net = np.clip(raw_bank[pool[0], :10], -1, 1).sum(0)
                differences = [float(np.linalg.norm(np.clip(raw_bank[index, :10], -1, 1).sum(0) - root_net))
                               for index in pool[1:]]
                chosen.append(pool[1 + int(np.argmax(differences))])
        else:
            for index in order:
                duplicate = (any(np.array_equal(np.clip(raw_bank[index, :10], -1, 1),
                                                np.clip(raw_bank[prior, :10], -1, 1)) for prior in chosen)
                             if distinct_commit else any(torch.equal(bank[0, index], bank[0, prior]) for prior in chosen))
                if not duplicate:
                    chosen.append(index)
                if len(chosen) == menu_size:
                    break
        if len(chosen) != menu_size and portfolio is None:
            raise ValueError("Native optimized sample bank lacks declared distinct menu")
        packed = bank[0, chosen].cpu().numpy().copy()
        if portfolio != "activity_ranked":
            np.testing.assert_array_equal(output["actions"][0].numpy(), packed[0])
        raw_controls = raw_bank[chosen].copy()
        delivered = np.stack([self.pack_controls(value).numpy() for value in raw_controls])
        np.testing.assert_allclose(delivered, packed, atol=3e-6, rtol=0)
        record = dict(raw=int(raw), horizon=horizon, selected_sample_ids=chosen,
                      nominal_costs=scores[chosen].cpu().tolist(), seconds=time.perf_counter() - began,
                      native=self.solver.solve_records[-1], resource=resource,
                      planner_config=self.config, gpu_milliseconds=None if gpu_start is None else gpu_start.elapsed_time(gpu_end),
                      effective_solver_seed=int(self.solver.torch_gen.initial_seed()),
                      selected_final_ranks=[order.index(index) for index in chosen],
                      captured_final_cost_verification_max_abs=final_cost_max_abs)
        if portfolio is not None:
            record.update(portfolio=portfolio, distinct_pool_size=len(pool),
                          no_second_distinct_commit=len(chosen) < 2)
        if portfolio == "activity_ranked":
            record["selected_distinct_ranks"] = distinct_ranks
        self.records.append(record)
        if self.progress_hook is not None:
            self.progress_hook(dict(event="solve_done", **record))
        if any(parameter.grad is not None for parameter in host.model.parameters()):
            raise AssertionError("Frozen native model acquired gradients")
        result = dict(actions=delivered, raw_actions=raw_controls, scores=scores[chosen].cpu(), record=record)
        if portfolio is not None:
            result.update(native_bank_actions=bank.to(device="cpu", copy=True), native_bank_costs=scores.cpu(),
                          sampler_before=sampler_before, sampler_after=self.rng_state())
        if "native_predictions" in captured:
            result["native_predictions"] = captured["native_predictions"][chosen].cpu()
        return result


def append_trace(trace, segment):
    for key in ("pixels", "proprio", "xy", "success", "controls"):
        trace[key].extend(segment[key])


def execute_plan(env, raw_controls, goal):
    result = run_controls(env, raw_controls, goal["xy"])
    result["controls"] = raw_controls.copy()
    return result


def goal_latent(host, goal, layout):
    if "latent" in goal:
        return goal["latent"].cpu()
    body = goal["proprio"][None] if "proprio" in goal else None
    return encode(host, goal["pixels"][None], body, visual_layout=layout)[0]


def closedloop(env, planner, goal, raw_start, pixels, proprio, *, before_block_hook=None, receipt_hook=None):
    """Execute replan/commit; hooks issue before each block and receive after it."""
    trace = {key: [] for key in ("pixels", "proprio", "xy", "success", "controls")}
    raw = raw_start
    while raw < DEADLINE:
        menu = planner.solve(pixels, proprio, goal, raw)
        count = min(COMMIT, menu["actions"].shape[1], (DEADLINE - raw) // STRIDE)
        if before_block_hook is None and receipt_hook is None:
            segment = execute_plan(env, menu["raw_actions"][0, :count * STRIDE], goal)
        else:
            pieces = []
            for i in range(count):
                if before_block_hook is not None:
                    before_block_hook(raw + i * STRIDE, menu["actions"][0, i])
                piece = execute_plan(env, menu["raw_actions"][0, i * STRIDE:(i + 1) * STRIDE], goal)
                if receipt_hook is not None:
                    receipt_hook(raw + (i + 1) * STRIDE, menu["actions"][0, i],
                                 piece["pixels"][0], piece["proprio"][0])
                pieces.append(piece)
            segment = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
        append_trace(trace, segment)
        raw += count * STRIDE
        pixels, proprio = segment["pixels"][-1], segment["proprio"][-1]
    return {key: np.asarray(value) for key, value in trace.items()}


def leaf(env, host, planner, goal, raw, prefix_hit, pixels, proprio, nominal=None):
    if nominal is None:
        trace = closedloop(env, planner, goal, raw, pixels, proprio)
    else:
        from replay_candidate import integration_state
        archived = nominal["plans_by_raw"][raw]
        np.testing.assert_array_equal(integration_state(env), archived["integration_state"])
        if not torch.equal(planner.rng_state(), archived["sampler_before"]):
            raise ValueError("Nominal reuse requires the exact original sampler boundary")
        trace = nominal_segment(nominal, raw, DEADLINE)
    hit = bool(prefix_hit or trace["success"].any())
    observed = encode(host, trace["pixels"], trace["proprio"], visual_layout=planner.config["visual_layout"])
    positive = np.flatnonzero(trace["success"])
    return dict(raw_time=raw, terminal_cost=float(not hit), success=hit, terminal_success=hit,
                continuation_raw_start=raw, continuation_actions=planner.pack_controls(trace["controls"]),
                continuation_observations=observed, nominal_policy_reused=nominal is not None,
                first_continuation_hit_raw=int(raw + positive[0] + 1) if len(positive) else -1), trace


def collect_node(env, host, planner, goal, raw, pixels, proprio, prefix_hit=False, second_raw=SECOND_RAW, nominal=None):
    from replay_candidate import integration_state

    state = integration_state(env)
    if nominal is None:
        menu = planner.solve(pixels, proprio, goal, raw, menu_size=2,
                             distinct_commit=planner.config["budget"] == "author_default")
    else:
        saved_plan = nominal["plans_by_raw"][raw]
        np.testing.assert_array_equal(state, saved_plan["integration_state"])
        menu = archived_menu(planner, saved_plan, env)
        planner.set_rng_state(saved_plan["sampler_after"])
    sampler = planner.rng_state()
    np.testing.assert_array_equal(integration_state(env), state)
    actual, full_hits, children, raw_archive = [], [], [], []
    for index in range(2):
        restore(env, state)
        probe = execute_plan(env, menu["raw_actions"][index], goal)
        actual.append(encode(host, probe["pixels"], probe["proprio"], visual_layout=planner.config["visual_layout"]))
        full_hits.append(bool(probe["success"].any()))
        restore(env, state)
        planner.set_rng_state(sampler)
        if nominal is not None and index == 0:
            edge = nominal_segment(nominal, raw, raw + COMMIT * STRIDE)
            np.testing.assert_array_equal(edge["controls"], menu["raw_actions"][index, :COMMIT * STRIDE])
            restore(env, nominal["plans_by_raw"][raw + COMMIT * STRIDE]["integration_state"])
        else:
            edge = execute_plan(env, menu["raw_actions"][index, :COMMIT * STRIDE], goal)
        np.testing.assert_array_equal(edge["xy"], probe["xy"][:COMMIT * STRIDE])
        np.testing.assert_array_equal(edge["proprio"], probe["proprio"][:COMMIT])
        delta = np.abs(edge["pixels"].astype(np.int16) - probe["pixels"][:COMMIT].astype(np.int16))
        if int(delta.max()) > 1:
            raise ValueError("Candidate probe/commit render mismatch exceeds1ULP")
        # Ground committed observations using the actual committed render.
        actual[-1][:COMMIT] = encode(host, edge["pixels"], edge["proprio"], visual_layout=planner.config["visual_layout"])
        next_raw = raw + COMMIT * STRIDE
        hit = bool(prefix_hit or edge["success"].any())
        if next_raw == second_raw and not hit:
            child, archive = collect_node(env, host, planner, goal, next_raw,
                                          edge["pixels"][-1], edge["proprio"][-1], hit, second_raw,
                                          nominal if index == 0 else None)
        else:
            child, archive = leaf(env, host, planner, goal, next_raw, hit,
                                  edge["pixels"][-1], edge["proprio"][-1], nominal if index == 0 else None)
        child.update(edge_actions=torch.from_numpy(menu["actions"][index, :COMMIT].copy()),
                     edge_observations=actual[-1][:COMMIT].clone(), edge_hit=bool(edge["success"].any()))
        children.append(child)
        raw_archive.append(dict(probe=probe, edge=edge, continuation=archive,
                                probe_commit_xy_exact=True, probe_commit_body_exact=True,
                                probe_commit_rgb_max_ulp=int(delta.max())))
    actual = torch.stack(actual)
    target = goal_latent(host, goal, planner.config["visual_layout"])
    true_scores = (actual[:, -2:] - target).square().sum((-1, -2))
    node = dict(raw_time=raw, candidate_actions=torch.from_numpy(menu["actions"].copy()),
                candidate_actual=actual, candidate_observed=torch.ones(actual.shape[:2], dtype=torch.bool),
                candidate_nominal_scores=menu["scores"], candidate_true_scores=true_scores,
                candidate_full_success=torch.tensor(full_hits), children=children)
    return node, dict(raw=raw, state=state, menu=menu, branches=raw_archive)


def _save_trace(path, trace):
    # Raw archives are .pt so variable-depth trees and native tensors remain explicit.
    torch.save(trace, path)


def nominal_path(source):
    capacity = AUTHOR_NOMINAL / "VALID_CAPACITY.json"
    if source < 4 and capacity.exists():
        bound = json.loads(capacity.read_text(encoding="utf-8"))
        cells = bound.get("tasks", bound.get("sources", []))
        if isinstance(cells, list):
            match = next((cell for cell in cells if int(cell.get("source", cell.get("task", -1))) == source), None)
            if match is not None:
                path = match.get("trace", match.get("trace_file", match.get("data_path")))
                if path is not None:
                    return Path(path)
    if source == 0:
        return AUTHOR_NOMINAL / "tasks/task0.pt"
    directory = "isolated_repairs" if source < 4 else "held_nominal"
    return AUTHOR_NOMINAL / directory / f"task{source}/tasks/task{source}.pt"


def nominal_segment(nominal, start, end):
    facts = [nominal["facts_by_raw"][raw] for raw in range(start + STRIDE, end + 1, STRIDE)]
    images = np.stack([np.asarray(fact["pixels"]).reshape(-1, 64, 64, 3)[0] for fact in facts])
    bodies = []
    for fact in facts:
        body = np.asarray(fact["proprio"]).reshape(-1, np.asarray(fact["proprio"]).shape[-1])[0]
        bodies.append(body[2:] if len(body) == 29 else body)
    return dict(pixels=images, proprio=np.asarray(bodies), xy=nominal["xy"][start:end].copy(),
                success=nominal["success"][start:end].copy(), controls=nominal["actions"][start:end].copy())


def archived_menu(planner, plan, env):
    bank, scores = plan["optimized_bank"][0], plan["final_costs"][0]
    order = plan["final_costs"].argsort(dim=1)[0].tolist()
    raw = planner.scaler.inverse_transform(bank.numpy().reshape(-1, 8).copy()).reshape(len(bank), -1, 8)
    bounds = np.asarray(env.model.actuator_ctrlrange)
    lower, upper = bounds[:, 0], bounds[:, 1]
    chosen = []
    for candidate in order:
        effective = np.clip(raw[candidate, :10], lower, upper)
        if not any(np.array_equal(effective, np.clip(raw[prior, :10], lower, upper)) for prior in chosen):
            chosen.append(candidate)
        if len(chosen) == 2:
            break
    if len(chosen) != 2:
        raise ValueError("Archived native bank has no second distinct actual10-control commitment")
    torch.testing.assert_close(bank[chosen[0]], plan["selected"][0], atol=0, rtol=0)
    commands = raw[chosen].copy()
    record = dict(raw=int(plan["raw"]), horizon=bank.shape[1], selected_sample_ids=chosen,
                  selected_final_ranks=[order.index(i) for i in chosen],
                  nominal_costs=scores[chosen].tolist(), reused_native_bank=True,
                  seconds=0., original_native_record=plan["native_record"],
                  effective_solver_seed=int(planner.solver.torch_gen.initial_seed()))
    planner.records.append(record)
    return dict(actions=np.stack([planner.pack_controls(value).numpy() for value in commands]),
                raw_actions=commands, scores=scores[chosen].clone(), record=record)


def prepared_rgb_to_uint8(value):
    pixels = np.asarray(value).reshape(-1, 3, 64, 64)[0]
    mean = np.asarray((.485, .456, .406), dtype=np.float32)[:, None, None]
    scale = np.asarray((.229, .224, .225), dtype=np.float32)[:, None, None]
    return np.clip(np.rint((pixels * scale + mean) * 255.), 0, 255).astype(np.uint8).transpose(1, 2, 0)


@torch.no_grad()
def load_author_nominal(host, source):
    path = nominal_path(source)
    nominal = torch.load(path, weights_only=False, map_location="cpu")
    if nominal["source"] != source or len(nominal["actions"]) != DEADLINE:
        raise ValueError("Need a complete real nominal350-control activity for the declared source")
    nominal["plans_by_raw"] = {int(plan["raw"]): plan for plan in nominal["plans"]}
    nominal["facts_by_raw"] = {int(fact["raw"]): fact for fact in nominal["facts"]}
    for fact in nominal["facts"]:
        if not np.asarray(fact["pixels"]).any():
            raise ValueError("Black nominal RGB cannot become a normal activity tree")
    first = nominal["initial"]["public_info"]
    goal_pixels = prepared_rgb_to_uint8(first["goal"])
    goal_normalized = torch.as_tensor(np.asarray(first["goal_proprio"]).copy(), device=host.device).reshape(1, 1, 27)
    goal_image = torch.as_tensor(np.asarray(first["goal"]).copy(), device=host.device).reshape(1, 1, 3, 64, 64)
    if not goal_pixels.any() or not np.asarray(prepared_rgb_to_uint8(first["pixels"])).any():
        raise ValueError("Prepared nominal start/goal is black")
    latent = host.model.encode(dict(pixels=goal_image, proprio=goal_normalized))["embed_0"][0, 0].cpu()
    raw_body = (goal_normalized[0, 0].double() * host.proprio_std + host.proprio_mean).float().cpu().numpy()
    goal = dict(pixels=goal_pixels, proprio=raw_body, prepared_proprio=goal_normalized.cpu(), latent=latent,
                xy=np.asarray(nominal["initial"]["goal_xy"]).copy())
    hit = np.linalg.norm(nominal["xy"] - goal["xy"], axis=-1) <= 1.
    np.testing.assert_array_equal(hit, nominal["success"])
    return nominal, goal, path


def collect_author(output=AUTHOR_OUTPUT, stage="fit"):
    """Bounded fit-first cohort; caller launches held nominals only after gate."""
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path[:0] = [str(RUNTIME), str(CODE / "h_jepa"), str(CODE)]
    from ant_host import AntHost
    from collect_activity_support import observe
    from ogbench.locomaze.maze import make_maze_env
    from torch.nn.attention import SDPBackend, sdpa_kernel

    output.mkdir(parents=True, exist_ok=True)
    (output / "raw").mkdir(exist_ok=True)
    frozen = protocol("ant_author230")
    protocol_file = output / "PROTOCOL.json"
    if protocol_file.exists():
        if json.loads(protocol_file.read_text(encoding="utf-8")) != frozen:
            raise ValueError("Preserve a different frozen author activity protocol")
    else:
        write_json(protocol_file, frozen)
    rows, summaries = [], []
    for split, ids in frozen["source_split"].items():
        for source in ids:
            summary_file, row_file = output / f"SOURCE_{source}.json", output / f"ROW_{source}.pt"
            if summary_file.exists():
                summaries.append(json.loads(summary_file.read_text(encoding="utf-8")))
                if row_file.exists():
                    rows.append(torch.load(row_file, weights_only=True, map_location="cpu"))
    def fit_ready():
        fit = [row for row in summaries if row["split"] == "fit"]
        return len(fit) == 4 and sum(bool(row["mixed_terminal"]) for row in fit) >= 2
    if stage == "dev" and not fit_ready():
        raise ValueError("HeldGPU work requires all4 fit results and at least2 independently mixed fit sources")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    host, started = AntHost("cuda"), time.perf_counter()
    for source in frozen["source_split"][stage]:
        if any(row["source"] == source for row in summaries):
            continue
        began, env = time.perf_counter(), None
        try:
            with sdpa_kernel(SDPBackend.MATH):
                nominal, goal, source_file = load_author_nominal(host, source)
                env = make_maze_env("ant", "maze", maze_type="medium", ob_type="pixels", render_mode=None,
                                    width=64, height=64, camera_name="back", terminate_at_goal=False)
                env.reset(seed=None)
                env.set_goal(goal_xy=goal["xy"])
                env._ob_type, env._goal_tol = "states", 1.
                restore(env, nominal["initial"]["integration_state"])
                initial_rgb, initial_body = observe(env)
                initial_saved_rgb = prepared_rgb_to_uint8(nominal["initial"]["public_info"]["pixels"])
                if not initial_rgb.any():
                    raise ValueError("Fresh author branch renderer returned black RGB")
                prefix = nominal_segment(nominal, 0, ROOT_RAW)
                planner = NativePlanner(host, seed=42 + source, budget="author_default")
                prefix_hit = bool(prefix["success"].any())
                if prefix_hit:
                    tree, raw_tree = None, dict(solved_before_root=True, continuation=nominal_segment(nominal, ROOT_RAW, DEADLINE))
                    costs = [0.]
                else:
                    restore(env, nominal["plans_by_raw"][ROOT_RAW]["integration_state"])
                    tree, raw_tree = collect_node(env, host, planner, goal, ROOT_RAW,
                                                  prefix["pixels"][-1], prefix["proprio"][-1], nominal=nominal)
                    def leaf_costs(node):
                        return [node["terminal_cost"]] if "terminal_cost" in node else [x for child in node["children"] for x in leaf_costs(child)]
                    costs = leaf_costs(tree)
                    history = encode(host, np.concatenate((initial_saved_rgb[None], prefix["pixels"])),
                                     np.concatenate((initial_body[None], prefix["proprio"])), visual_layout="native_contiguous")
                    row = dict(source=source, split=stage, goal_id=source, query_raw=ROOT_RAW, raw_query=ROOT_RAW,
                               raw_deadline=DEADLINE, hindsight_goal=False, prefix_hit=False, history_latents=history,
                               history_actions=planner.pack_controls(prefix["controls"]), goal=goal["latent"], root=tree)
                    torch.save(row, output / f"ROW_{source}.pt")
                    rows.append(row)
                _save_trace(output / "raw" / f"source{source}.pt", dict(source=source, split=stage, goal=goal,
                            nominal_file=str(source_file), prefix=prefix, initial_pixels=initial_saved_rgb,
                            initial_proprio=initial_body, tree=raw_tree, planner_records=planner.records))
                summary = dict(source=source, split=stage, prefix_hit=prefix_hit, tree_collected=tree is not None,
                               leaf_costs=costs, mixed_terminal=min(costs) != max(costs), seconds=time.perf_counter() - began,
                               reused_native_banks=sum(bool(record.get("reused_native_bank")) for record in planner.records),
                               new_native_solves=sum(not record.get("reused_native_bank", False) for record in planner.records),
                               resource=check_resources())
                write_json(output / f"SOURCE_{source}.json", summary)
                summaries.append(summary)
                torch.save(dict(schema=frozen["schema"], task="ant", protocol=frozen, meta=frozen, rows=rows,
                                fit=[r for r in rows if r["split"] == "fit"], dev=[r for r in rows if r["split"] == "dev"]),
                           output / "REAL_TREE_DATA.pt")
                write_json(output / "COLLECTION.json", dict(status="running", stage=stage, by_source=summaries,
                                                             seconds=time.perf_counter() - started))
                print(json.dumps(dict(event="source_done", **summary)), flush=True)
        except BaseException as error:
            write_json(output / f"FAILURE_{source}.json", dict(source=source, error=type(error).__name__, message=str(error),
                                                             resource=check_resources()))
            raise
        finally:
            if env is not None:
                if env.custom_renderer is not None:
                    env.custom_renderer.close()
                env.close()
    complete = len(summaries) == 8
    status = "complete" if complete else ("fit_gate_passed_dev_pending" if fit_ready() else "fit_gate_failed")
    write_json(output / "COLLECTION.json", dict(status=status, stage=stage, by_source=summaries,
                                                 dev_stage="complete" if complete else ("pending" if fit_ready() else "unrun"),
                                                 seconds=time.perf_counter() - started))


def collect(output=OUTPUT, task_limit=None, case="late230"):
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path[:0] = [str(RUNTIME), str(CODE / "h_jepa"), str(CODE)]
    from ant_host import AntHost
    from collect_activity_support import observe
    from torch.nn.attention import SDPBackend, sdpa_kernel

    output.mkdir(parents=True, exist_ok=True)
    frozen = protocol(case)
    root_raw, second_raw = frozen["decision_raw"]
    protocol_path = output / "PROTOCOL.json"
    if protocol_path.exists():
        prior = json.loads(protocol_path.read_text(encoding="utf-8"))
        # The initial late protocol predates explicit naming of its unchanged case.
        if "protocol_case" not in prior and case == "late230":
            prior.update(protocol_case="late230", source_rule=frozen["source_rule"], branch_roots=frozen["branch_roots"])
        if prior != frozen:
            raise ValueError("Existing standard collection protocol differs")
    else:
        write_json(protocol_path, frozen)
    amendment = dict(reason="Supervisor authorized removing precautionary512MiB abort after normal CUDA lazy-load working set; native task/search/seed unchanged",
                     old_available_ram_abort_mib=512, available_ram_abort_mib=None,
                     policy="retain telemetry and genuine allocation failures; do not terminate user apps")
    amendment_file = output / "RESOURCE_POLICY_AMENDMENT.json"
    if not amendment_file.exists():
        write_json(amendment_file, amendment)
    frozen = dict(frozen, limits=dict(frozen["limits"], min_available_ram_mib=None),
                  resource_policy_amendment=amendment)
    frozen["actual_horizon_by_raw"] = {str(raw): planning_horizon(raw) for raw in (root_raw, second_raw)}
    write_json(output / "EFFECTIVE_PROTOCOL.json", frozen)
    (output / "raw").mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(6 * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
    host = AntHost("cuda")
    payload = torch.load(TASKS, mmap=True, weights_only=False, map_location="cpu")
    if len(payload["data"]) != 50:
        raise ValueError("Expected official50-task Ant pack")
    started = time.perf_counter()
    summaries, rows = [], []
    assignments = [(split, source) for split, sources in frozen["source_split"].items() for source in sources]
    if task_limit is not None:
        assignments = assignments[:task_limit]
    for split, source in assignments:
        summary_file, row_file = output / f"SOURCE_{source}.json", output / f"ROW_{source}.pt"
        if summary_file.exists():
            summaries.append(json.loads(summary_file.read_text(encoding="utf-8")))
            if row_file.exists():
                rows.append(torch.load(row_file, weights_only=True, map_location="cpu"))
            continue
        task_started = time.perf_counter()
        wrapper, prefix, planner, setup = None, None, None, None
        try:
            check_resources()
            wrapper, env, goal, setup = setup_task(payload["data"][source])
            planner = NativePlanner(host, verify_final_cost=source == assignments[0][1])
            with sdpa_kernel(SDPBackend.MATH):
                pixels, body = observe(env)
                initial_pixels, initial_body = pixels.copy(), body.copy()
                prefix = {key: [] for key in ("pixels", "proprio", "xy", "success", "controls")}
                raw = 0
                while raw < root_raw:
                    menu = planner.solve(pixels, body, goal, raw)
                    segment = execute_plan(env, menu["raw_actions"][0, :COMMIT * STRIDE], goal)
                    append_trace(prefix, segment)
                    raw += COMMIT * STRIDE
                    pixels, body = segment["pixels"][-1], segment["proprio"][-1]
                    print(json.dumps(dict(event="prefix", source=source, raw=raw,
                                          elapsed=time.perf_counter() - task_started,
                                          last_solve_seconds=menu["record"]["seconds"],
                                          resource=menu["record"]["resource"])), flush=True)
                prefix = {key: np.asarray(value) for key, value in prefix.items()}
                prefix_hit = bool(prefix["success"].any())
                if prefix_hit:
                    terminal, tail = leaf(env, host, planner, goal, root_raw, True, pixels, body)
                    tree = None
                    raw_tree = dict(solved_before_root=True, continuation=tail, terminal=terminal)
                else:
                    tree, raw_tree = collect_node(env, host, planner, goal, root_raw, pixels, body,
                                                  second_raw=second_raw)
                    history_pixels = np.concatenate((initial_pixels[None], prefix["pixels"]))
                    history_body = np.concatenate((initial_body[None], prefix["proprio"]))
                    row = dict(source=source, split=split, goal_id=source, hindsight_goal=False,
                               query_raw=root_raw, raw_query=root_raw, raw_deadline=DEADLINE,
                               history_latents=encode(host, history_pixels, history_body),
                               history_actions=host.pack_actions(prefix["controls"][None]).cpu()[0],
                               goal=encode(host, goal["pixels"][None], goal["proprio"][None])[0],
                               prefix_hit=False, root=tree)
                    torch.save(row, row_file)
                    rows.append(row)
                _save_trace(output / "raw" / f"source{source}.pt",
                            dict(source=source, split=split, setup=setup, goal=goal, prefix=prefix,
                                 tree=raw_tree, planner_records=planner.records))
                def costs(node):
                    return ([node["terminal_cost"]] if "terminal_cost" in node else
                            [x for child in node["children"] for x in costs(child)])
                leaf_costs = [0.] if tree is None else costs(tree)
                summary = dict(source=source, split=split, prefix_hit=prefix_hit,
                               tree_collected=tree is not None, leaf_costs=leaf_costs,
                               mixed_terminal=min(leaf_costs) != max(leaf_costs),
                               solves=len(planner.records), seconds=time.perf_counter() - task_started,
                               peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(), resource=check_resources())
                write_json(summary_file, summary)
                summaries.append(summary)
                packet = dict(schema=frozen["schema"], protocol=frozen, meta=frozen, task="ant", rows=rows,
                              fit=[r for r in rows if r["split"] == "fit"],
                              dev=[r for r in rows if r["split"] == "dev"])
                torch.save(packet, output / "REAL_TREE_DATA.pt")
                write_json(output / "COLLECTION.json", dict(status="running", by_source=summaries,
                                                             seconds=time.perf_counter() - started))
                print(json.dumps(dict(event="source_done", **summary)), flush=True)
        except BaseException as error:
            attempt = len(list(output.glob("FAILURE_*.json")))
            write_json(output / f"FAILURE_{attempt}.json",
                       dict(source=source, split=split, exception=type(error).__name__, message=str(error),
                            seconds=time.perf_counter() - task_started,
                            available_ram_bytes=psutil.virtual_memory().available,
                            rss_bytes=psutil.Process().memory_info().rss,
                            solves=[] if planner is None else planner.records))
            if setup is not None:
                _save_trace(output / "raw" / f"partial_source{source}_attempt{attempt}.pt",
                            dict(setup=setup, prefix=prefix))
            raise
        finally:
            if wrapper is not None:
                if wrapper.env.custom_renderer is not None:
                    wrapper.env.custom_renderer.close()
                wrapper.close()
        gc.collect()
    complete = len(summaries) == sum(map(len, frozen["source_split"].values()))
    write_json(output / "COLLECTION.json", dict(status="complete" if complete else "partial",
                                                 by_source=summaries, seconds=time.perf_counter() - started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--task-limit", type=int)
    parser.add_argument("--protocol-case", choices=("late230", "early130", "ant_author230"), default="late230")
    parser.add_argument("--author-stage", choices=("fit", "dev"), default="fit")
    args = parser.parse_args()
    if args.protocol_case == "ant_author230":
        collect_author(args.output or AUTHOR_OUTPUT, stage=args.author_stage)
    else:
        destination = args.output or (OUTPUT if args.protocol_case == "late230" else OUTPUT / "early130")
        collect(destination, args.task_limit, args.protocol_case)
