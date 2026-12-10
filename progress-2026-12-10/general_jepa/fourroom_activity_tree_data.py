"""Real native FourRoom trees on a frozen source split and unchanged physics."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from copy import deepcopy
from pathlib import Path
import sys
import time
import traceback
import cloudpickle

import numpy as np
import torch

from general_jepa.ant_standard_activity_data import (CODE, RUNTIME, NativePlanner, encode,
                                                    planner_config, write_json, check_resources)

OUTPUT = Path(__file__).resolve().parent / "results/fourroom_native_activity_20261210"
ORIGINAL_OUTPUT = OUTPUT
RECOVERY_OUTPUT = Path(__file__).resolve().parent / "results/fourroom_native_recovery_20261210"
ASSETS = RUNTIME.parents[1] / "prbd_fourroom_preflight_20261202/assets"
TASK_PACK = ASSETS / "fourroom_tp35_cross2_goal75_n50_d1.pt"
SPLIT = {"fit": [0, 1, 3, 7, 8, 11], "dev": [25, 29, 30, 34]}
ROOT_RAW, SECOND_RAW, DEADLINE, STRIDE, COMMIT = 130, 140, 210, 5, 2


class PauseRequested(RuntimeError):
    pass


def protocol():
    return dict(schema="ant_standard_closedloop_tree_v1", task="fourroom", cohort="fourroom_native130",
                task_pack=str(TASK_PACK), checkpoint=str(ASSETS / "fourroom_lewm_object.ckpt"),
                normalizer=str(ASSETS / "normalizer.pt"), source_split=SPLIT,
                fit_sources=SPLIT["fit"], dev_sources=SPLIT["dev"], seed=42,
                solver_seed_by_task={str(i): 42 + i for ids in SPLIT.values() for i in ids},
                solver_seed_rule="author defaultchunk1 base42+official taskID",
                env_reset_seed=None, sensor_dim=192, visual_dim=192,
                environment_seed="reset(None), unchanged author loaded taskpack lacking seed column",
                planner=planner_config("fourroom_author_default"), query_raw=130,
                decision_raw=[130, 140], deadline_raw=210, stride=5, commit_raw=10,
                horizon=23, cost_last_n=2, decisions=2, menu_size=2,
                actual_horizon_by_raw={"130": 9, "140": 8}, latent_dim=192, action_dim=10,
                setup="unchanged World.evaluate_from_dataset seed/variation/state/goal/distractor/closeddoor setup",
                source_rule="first6 historical official successes byID fit; previously fixed positive25/29/30/34 dev; no new outcome selection",
                candidate_definition="first2 native optimized final-bank ranks with distinct actually clamped committed10 controls",
                candidate_grounding="full original candidate controls on exact cloned physical+RNG root; restore separately for commit and replanning",
                continuation="same frozen native200sample/max90 AdamW.1 policy repeatedly replans to raw210; no fixed tails",
                success="OR actual terminated raw1..210, native strict distance<16px; raw0 excluded",
                after_success="continue same native physical diagnostic to210; retain cumulative hit, no autoreset",
                retention="all assigned sources/results, including flat trees and roots solved before130",
                parameter_policy="frozen checkpoint, only candidate actions optimize; no changes to core method")


def save_pt(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def setup_original_world(host, payload, source):
    """Stop original evaluation after complete setup and before its first action."""
    import planning_eval as author
    import stable_worldmodel as swm
    from omegaconf import OmegaConf

    class SetupReady(Exception):
        pass
    class SetupWorld(swm.World):
        def step(self):
            raise SetupReady

    cfg = author.load_eval_config("fourroom_flat")
    cfg.policy = str(ASSETS / "fourroom_lewm_object.ckpt")
    cfg.cache_dir = str(ASSETS)
    cfg.eval.num_eval, cfg.seed = 1, 42 + source
    cfg.world.max_episode_steps = 2 * DEADLINE
    process = author._build_eval_process_from_policy_normalizer(cfg, model=host.model)
    transforms = {"pixels": author.img_transform(cfg), "goal": author.img_transform(cfg)}
    policy = author._build_policy(cfg, process, transforms, model=host.model)
    world = SetupWorld(**OmegaConf.to_container(cfg.world, resolve=True), image_shape=(224, 224))
    world.set_policy(policy)
    subset = dict(payload, data=[dict(payload["data"][source])], episodes_idx=[source])
    try:
        world.evaluate_from_dataset(None, episodes_idx=None, start_steps=None,
                                    goal_offset_steps=cfg.eval.goal_offset_steps, eval_budget=DEADLINE,
                                    callables=OmegaConf.to_container(cfg.eval.callables, resolve=True),
                                    load_eval_trajs_path=subset, process=process,
                                    start_state_mode=cfg.eval.get("start_state_mode", "dataset_full"),
                                    goal_state_mode=cfg.eval.get("goal_state_mode", "dataset_full"))
    except SetupReady:
        return world, cfg
    raise RuntimeError("Original setup did not reach its first physical action boundary")


def image(env):
    value = np.asarray(env.render())
    if value.shape != (224, 224, 3) or value.dtype != np.uint8:
        raise ValueError("Need original FourRoom224px RGB")
    return value.copy()


def controls(env, commands):
    from runs.prbd_fourroom_preflight_20261202.collect import advance, rng_record
    result = {key: [] for key in ("pixels", "xy", "distractors", "distance", "success")}
    for index, command in enumerate(commands, 1):
        xy, moving, distance, hit = advance(env, command)
        for key, value in (("xy", xy), ("distractors", moving), ("distance", distance), ("success", hit)):
            result[key].append(value)
        if index % STRIDE == 0:
            result["pixels"].append(image(env))
    value = {key: np.asarray(items) for key, items in result.items()}
    value["controls"] = np.asarray(commands).copy()
    value["rng_after"] = rng_record(env)
    return value


def merged(first, second):
    return {key: np.concatenate((first[key], second[key])) for key in
            ("pixels", "xy", "distractors", "distance", "success", "controls")}


def rollout(env, planner, goal, raw, until=DEADLINE, checkpoint=None):
    trace = None
    while raw < until:
        menu = planner.solve(image(env), None, goal, raw)
        count = min(COMMIT, menu["actions"].shape[1], (until - raw) // STRIDE)
        segment = controls(env, menu["raw_actions"][0, :count * STRIDE])
        trace = segment if trace is None else merged(trace, segment)
        raw += count * STRIDE
        if checkpoint is not None:
            checkpoint(trace, raw)
    return trace


def leaf(env, host, planner, goal, raw, previous_hit):
    trace = rollout(env, planner, goal, raw)
    hit = bool(previous_hit or trace["success"].any())
    return dict(raw_time=raw, terminal_cost=float(not hit), success=hit, terminal_success=hit,
                continuation_raw_start=raw, continuation_actions=planner.pack_controls(trace["controls"]),
                continuation_observations=encode(host, trace["pixels"], visual_layout="native_contiguous")), trace


def collect_node(env, host, planner, goal, raw, second_raw=SECOND_RAW, portfolio=None):
    from runs.prbd_fourroom_preflight_20261202.collect import rng_record, fact
    menu = planner.solve(image(env), None, goal, raw, menu_size=2, distinct_commit=True, portfolio=portfolio)
    sampler = planner.rng_state()
    root_rng, root_fact, root_image = rng_record(env), fact(env), image(env)
    if len(menu["actions"]) == 1:
        edge = controls(env, menu["raw_actions"][0, :10])
        later = rollout(env, planner, goal, raw + 10)
        trace = merged(edge, later)
        hit = bool(trace["success"].any())
        return dict(raw_time=raw, terminal_cost=float(not hit), success=hit, terminal_success=hit,
                    continuation_raw_start=raw, continuation_actions=planner.pack_controls(trace["controls"]),
                    continuation_observations=encode(host, trace["pixels"], visual_layout="native_contiguous"),
                    branch_reason="native_bank_has_no_second_distinct_commit"), trace
    children, actual, full_hits, branches = [], [], [], []
    for candidate in range(2):
        probe_env, edge_env = deepcopy(env), deepcopy(env)
        try:
            for copied in (probe_env, edge_env):
                assert rng_record(copied) == root_rng
                np.testing.assert_array_equal(fact(copied)[0], root_fact[0])
                np.testing.assert_array_equal(image(copied), root_image)
            probe = controls(probe_env, menu["raw_actions"][candidate])
            edge = controls(edge_env, menu["raw_actions"][candidate, :10])
            np.testing.assert_array_equal(probe["xy"][:10], edge["xy"])
            np.testing.assert_array_equal(probe["distractors"][:10], edge["distractors"])
            np.testing.assert_array_equal(probe["pixels"][:2], edge["pixels"])
            actual.append(encode(host, probe["pixels"], visual_layout="native_contiguous"))
            full_hits.append(bool(probe["success"].any()))
            planner.set_rng_state(sampler)
            next_raw, hit = raw + 10, bool(edge["success"].any())
            if next_raw == second_raw and not hit:
                child, continuation = collect_node(edge_env, host, planner, goal, next_raw, second_raw, portfolio)
            else:
                child, continuation = leaf(edge_env, host, planner, goal, next_raw, hit)
            child.update(edge_actions=torch.from_numpy(menu["actions"][candidate, :2].copy()),
                         edge_observations=actual[-1][:2].clone(), edge_hit=hit)
            children.append(child)
            branches.append(dict(probe=probe, edge=edge, continuation=continuation))
        finally:
            probe_env.close()
            edge_env.close()
    actual = torch.stack(actual)
    goal_latent = encode(host, goal["pixels"][None], visual_layout="native_contiguous")[0]
    node = dict(raw_time=raw, candidate_actions=torch.from_numpy(menu["actions"].copy()),
                candidate_actual=actual, candidate_observed=torch.ones(actual.shape[:2], dtype=torch.bool),
                candidate_nominal_scores=menu["scores"], candidate_true_scores=(actual[:, -2:] - goal_latent).square().sum((-1, -2)),
                candidate_full_success=torch.tensor(full_hits), children=children)
    return node, dict(raw=raw, root_rng=root_rng, root_image=root_image,
                      root_env_bytes=cloudpickle.dumps(env), menu=menu, branches=branches)


def native_rank0_path(archive):
    trace, node = archive["prefix"], archive["tree"]
    if node.get("solved_before_root", False):
        return merged(trace, node["continuation"])
    while "branches" in node:
        first = node["branches"][0]
        trace = merged(trace, first["edge"])
        node = first["continuation"]
    return merged(trace, node)


def recovery_protocol():
    original = json.loads((ORIGINAL_OUTPUT / "COLLECTION.json").read_text())
    if original["status"] != "complete" or {row["source"] for row in original["by_source"]} != {x for ids in SPLIT.values() for x in ids}:
        raise ValueError("Freeze recovery only after every original declared source completed")
    events, queries = {}, {}
    for row in original["by_source"]:
        source = row["source"]
        archive = torch.load(ORIGINAL_OUTPUT / "raw" / f"source{source}.pt", map_location="cpu", weights_only=False)
        hit = np.flatnonzero(native_rank0_path(archive)["success"])
        first = int(hit[0] + 1) if len(hit) else None
        events[str(source)] = first
        tick = min(180, 10 * (((first if first is not None else 211) - 1) // 10))
        queries[str(source)] = tick if tick >= 140 else None
    from stable_worldmodel.solver.solver import get_planning_horizon
    clocks = sorted({tick + offset for tick in queries.values() if tick is not None for offset in (0, 10)})
    value = protocol()
    value.update(cohort="fourroom_event50", protocol_case="fourroom_event50", query_raw=None,
                 query_by_source=queries, decision_raw=None,
                 decision_raw_by_source={key: [] if tick is None else [tick, tick + 10] for key, tick in queries.items()},
                 original_rank0_first_hit_raw_by_source=events,
                 actual_horizon_by_raw={str(tick): get_planning_horizon(configured_horizon=23, replanning_interval=10,
                                                                      steps_taken=tick, eval_budget=210) for tick in clocks},
                 original_collection=str(ORIGINAL_OUTPUT),
                 event_rule="h=first hit of original real native rank0 path, else211; t=min180,10*floor((h-1)/10); branchonlyt>=140 andunsolved",
                 candidate_definition="rank0 plus maximum clipped consumed10 net-command separation amongfirst50 native-ranked distinctclipped commitments; native-rank ties",
                 candidate_pool_max=50,
                 pool_role="retain credible native scores while selecting different net motion; report chosen rank/cost and actual separation, never tune/reselect afteroutcomes",
                 stage_order="all6 FIT first; DEV only if at least2 independent FITsources have mixed actual leaves; no further acquisition afterthis recovery",
                 dev_gate=dict(minimum_independent_mixed_fit_sources=2, otherwise="DEV unrun; acquisition ends"),
                 reuse="replay exact recorded native rank0 prefix from saved physical/RNGsetup; restore native sampler with recorded seed/initdrawclock; one native solve per new menu, no prefixoptimizationrerun")
    return value


def restore_native_sampler(planner, source, query):
    from stable_worldmodel.solver.solver import get_planning_horizon
    first = 0
    live_file = ORIGINAL_OUTPUT / "raw" / f"source{source}_liveprefix.pt"
    if live_file.exists():
        saved = torch.load(live_file, map_location="cpu", weights_only=False)
        if int(saved["raw"]) <= query:
            planner.set_rng_state(saved["sampler_state"])
            first = int(saved["raw"])
    # Native action_noise=0 and frozen eval model consume this generator only in
    # init_action. Repeating those initializations restores its exact clock,
    # without optimizing actions, querying a model, or executing a new prefix.
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        for raw in range(first, query, 10):
            horizon = get_planning_horizon(configured_horizon=23, replanning_interval=10,
                                           steps_taken=raw, eval_budget=210)
            planner.solver.init_action(None, planning_horizon=horizon)


def collect_recovery(stage="fit"):
    global OUTPUT
    OUTPUT = RECOVERY_OUTPUT
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path[:0] = [str(RUNTIME.parent), str(RUNTIME), str(CODE / "h_jepa"), str(CODE)]
    from fourroom_host import FourRoomRolloutHost
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from runs.prbd_fourroom_preflight_20261202.collect import rng_record

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "raw").mkdir(exist_ok=True)
    frozen = recovery_protocol()
    protocol_file = OUTPUT / "PROTOCOL.json"
    if protocol_file.exists():
        if json.loads(protocol_file.read_text()) != frozen:
            raise ValueError("Preserve a different frozen event recovery protocol")
    else:
        write_json(protocol_file, frozen)
    rows, summaries = [], []
    for source in [i for ids in SPLIT.values() for i in ids]:
        summary_file, row_file = OUTPUT / f"SOURCE_{source}.json", OUTPUT / f"ROW_{source}.pt"
        if summary_file.exists():
            summaries.append(json.loads(summary_file.read_text()))
            if row_file.exists():
                rows.append(torch.load(row_file, weights_only=True, map_location="cpu"))
    def fit_ready():
        fit = [row for row in summaries if row["split"] == "fit"]
        return len(fit) == 6 and sum(bool(row["mixed_terminal"]) for row in fit) >= 2
    if stage == "dev" and not fit_ready():
        raise ValueError("Recovery DEV needs all6 FITresults and2 independently mixed FITsources")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    host, started = FourRoomRolloutHost("cuda"), time.perf_counter()
    for source in SPLIT[stage]:
        if any(row["source"] == source for row in summaries):
            continue
        began, env = time.perf_counter(), None
        def progress(item):
            item.update(source=source, split=stage, cohort="fourroom_event50")
            write_json(OUTPUT / "PROGRESS.json", item)
            print(json.dumps(item), file=sys.__stdout__, flush=True)
        try:
            with sdpa_kernel(SDPBackend.MATH):
                original = torch.load(ORIGINAL_OUTPUT / "raw" / f"source{source}.pt", map_location="cpu", weights_only=False)
                normal = native_rank0_path(original)
                goal, initial = original["goal"], original["initial"]
                query = frozen["query_by_source"][str(source)]
                planner = NativePlanner(host, seed=42 + source, budget="fourroom_author_default", progress_hook=progress)
                if query is None:
                    tree, branch_reason = None, "native_activity_already_settled_before_later_window"
                    prefix = original["prefix"]
                    tail = {key: normal[key][(130 // 5 if key == "pixels" else 130):]
                            for key in ("pixels", "xy", "distractors", "distance", "success", "controls")}
                    raw_tree = dict(unbranched=True, continuation=tail)
                    values = [float(not normal["success"].any())]
                else:
                    env = cloudpickle.loads(initial["env_bytes"])
                    prefix = controls(env, normal["controls"][:query])
                    expected = {key: normal[key][:(query // 5 if key == "pixels" else query)]
                                for key in ("pixels", "xy", "distractors", "distance", "success", "controls")}
                    for key in expected:
                        np.testing.assert_array_equal(prefix[key], expected[key])
                    restore_native_sampler(planner, source, query)
                    tree, raw_tree = collect_node(env, host, planner, goal, query, second_raw=query + 10, portfolio="net_top50")
                    branch_reason = tree.get("branch_reason")
                    def costs(node):
                        return [node["terminal_cost"]] if "terminal_cost" in node else [x for child in node["children"] for x in costs(child)]
                    values = costs(tree)
                    if "children" not in tree:
                        tree, raw_tree = None, dict(unbranched=True, continuation=raw_tree)
                    else:
                        row = dict(source=source, split=stage, goal_id=source, query_raw=query, raw_query=query,
                                   raw_deadline=210, prefix_hit=False, hindsight_goal=False,
                                   history_latents=encode(host, np.concatenate((initial["pixels"][None], prefix["pixels"])),
                                                          visual_layout="native_contiguous"),
                                   history_actions=planner.pack_controls(prefix["controls"]),
                                   goal=encode(host, goal["pixels"][None], visual_layout="native_contiguous")[0], root=tree)
                        save_pt(OUTPUT / f"ROW_{source}.pt", row)
                        rows.append(row)
                save_pt(OUTPUT / "raw" / f"source{source}.pt", dict(source=source, split=stage, goal=goal,
                         initial=initial, prefix=prefix, tree=raw_tree, original_native_file=str(ORIGINAL_OUTPUT / "raw" / f"source{source}.pt"),
                         planner_records=planner.records))
                summary = dict(source=source, split=stage, query_raw=query, tree_collected=tree is not None,
                               prefix_hit=bool(prefix["success"].any()), branch_reason=branch_reason, leaf_costs=values,
                               mixed_terminal=min(values) != max(values), seconds=time.perf_counter() - began,
                               solves=len(planner.records), source_event_first_hit=frozen["original_rank0_first_hit_raw_by_source"][str(source)],
                               resource=check_resources())
                write_json(OUTPUT / f"SOURCE_{source}.json", summary)
                summaries.append(summary)
                save_pt(OUTPUT / "REAL_TREE_DATA.pt", dict(schema=frozen["schema"], task="fourroom", protocol=frozen, meta=frozen,
                         rows=rows, fit=[r for r in rows if r["split"] == "fit"], dev=[r for r in rows if r["split"] == "dev"]))
                write_json(OUTPUT / "COLLECTION.json", dict(status="running", stage=stage, by_source=summaries,
                                                             seconds=time.perf_counter() - started))
                print(json.dumps(dict(event="source_done", **summary)), flush=True)
        except BaseException as error:
            write_json(OUTPUT / f"FAILURE_{source}.json", dict(source=source, error=type(error).__name__, message=str(error),
                                                             traceback=traceback.format_exc(), resource=check_resources()))
            raise
        finally:
            if env is not None:
                env.close()
    complete = len(summaries) == 10
    status = "complete" if complete else ("fit_gate_passed_dev_pending" if fit_ready() else "fit_gate_failed")
    write_json(OUTPUT / "COLLECTION.json", dict(status=status, stage=stage, by_source=summaries,
                                                 dev_stage="complete" if complete else ("pending" if fit_ready() else "unrun"),
                                                 seconds=time.perf_counter() - started))


def main():
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path[:0] = [str(RUNTIME.parent), str(RUNTIME), str(CODE / "h_jepa"), str(CODE)]
    from fourroom_host import FourRoomRolloutHost
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from runs.prbd_fourroom_preflight_20261202.collect import rng_record

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "raw").mkdir(exist_ok=True)
    frozen = protocol()
    if (OUTPUT / "PROTOCOL.json").exists():
        previous = json.loads((OUTPUT / "PROTOCOL.json").read_text())
        if previous != frozen:
            new_keys = {"env_reset_seed", "sensor_dim", "visual_dim"}
            if (dict(previous, **{key: frozen[key] for key in new_keys}) != frozen
                    or list(OUTPUT.glob("SOURCE_*.json")) or list((OUTPUT / "raw").iterdir())):
                raise ValueError("Preserve an existing different FourRoom acquisition protocol")
            (OUTPUT / "PROTOCOL.json").rename(OUTPUT / "SETUP_PROTOCOL_BEFORE_METADATA.json")
            write_json(OUTPUT / "PROTOCOL.json", frozen)
    else:
        write_json(OUTPUT / "PROTOCOL.json", frozen)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    host = FourRoomRolloutHost("cuda")
    payload = torch.load(TASK_PACK, mmap=True, map_location="cpu", weights_only=False)
    rows, summaries, began = [], [], time.perf_counter()
    for split, ids in SPLIT.items():
        for source in ids:
            row_file, summary_file = OUTPUT / f"ROW_{source}.pt", OUTPUT / f"SOURCE_{source}.json"
            if summary_file.exists():
                summaries.append(json.loads(summary_file.read_text()))
                if row_file.exists():
                    rows.append(torch.load(row_file, map_location="cpu", weights_only=True))
                continue
            if (OUTPUT / "PAUSE_REQUEST.json").exists():
                write_json(OUTPUT / "COLLECTION.json", dict(status="paused", by_source=summaries,
                                                             seconds=time.perf_counter() - began))
                return
            world, env = None, None
            source_began = time.perf_counter()
            def progress(item):
                item.update(source=source, split=split)
                write_json(OUTPUT / "PROGRESS.json", item)
                print(json.dumps(item), file=sys.__stdout__, flush=True)
                if item["event"] == "solve_done" and (OUTPUT / "PAUSE_REQUEST.json").exists():
                    raise PauseRequested("Stop after the current native solve, before its controls")
            try:
                with sdpa_kernel(SDPBackend.MATH):
                    setup_file = OUTPUT / "raw" / f"source{source}_setup.pt"
                    if setup_file.exists():
                        saved = torch.load(setup_file, map_location="cpu", weights_only=False)
                        initial, goal = saved["initial"], saved["goal"]
                        env = cloudpickle.loads(initial["env_bytes"])
                    else:
                        world, cfg = setup_original_world(host, payload, source)
                        # The physical environment contains all task/RNG state;
                        # MegaWrapper also carries an uncopyable rendering module.
                        env = deepcopy(world.envs.unwrapped.envs[0].unwrapped)
                        goal = dict(pixels=np.asarray(world.infos["goal"]).reshape(-1, 224, 224, 3)[0].copy(),
                                    xy=env.unwrapped.target_position.cpu().numpy().copy())
                        initial = dict(pixels=image(env), rng=rng_record(env), env_bytes=cloudpickle.dumps(env))
                        save_pt(setup_file, dict(initial=initial, goal=goal))
                    planner = NativePlanner(host, seed=42 + source, budget="fourroom_author_default", progress_hook=progress)
                    live_file = OUTPUT / "raw" / f"source{source}_liveprefix.pt"
                    existing_prefix, prefix_start = None, 0
                    if live_file.exists():
                        live = torch.load(live_file, map_location="cpu", weights_only=False)
                        prefix_start, existing_prefix = live["raw"], live["prefix"]
                        env.close()
                        env = cloudpickle.loads(live["env_bytes"])
                        planner.set_rng_state(live["sampler_state"])
                        planner.records = live["records"]
                    def checkpoint_prefix(new_trace, raw):
                        joined = new_trace if existing_prefix is None else merged(existing_prefix, new_trace)
                        save_pt(live_file, dict(raw=raw, prefix=joined, env_bytes=cloudpickle.dumps(env),
                                               sampler_state=planner.rng_state(), records=planner.records))
                    if prefix_start < ROOT_RAW:
                        new_prefix = rollout(env, planner, goal, prefix_start, ROOT_RAW, checkpoint=checkpoint_prefix)
                        prefix = new_prefix if existing_prefix is None else merged(existing_prefix, new_prefix)
                    else:
                        prefix = existing_prefix
                    prefix_hit = bool(prefix["success"].any())
                    save_pt(OUTPUT / "raw" / f"source{source}_prefix.pt", dict(initial=initial, goal=goal, prefix=prefix))
                    if prefix_hit:
                        terminal, tail = leaf(env, host, planner, goal, ROOT_RAW, True)
                        tree, raw_tree = None, dict(solved_before_root=True, terminal=terminal, continuation=tail)
                    else:
                        tree, raw_tree = collect_node(env, host, planner, goal, ROOT_RAW)
                        row = dict(source=source, split=split, goal_id=source, query_raw=130, raw_query=130,
                                   raw_deadline=210, prefix_hit=False, hindsight_goal=False,
                                   history_latents=encode(host, np.concatenate((initial["pixels"][None], prefix["pixels"])),
                                                          visual_layout="native_contiguous"),
                                   history_actions=planner.pack_controls(prefix["controls"]),
                                   goal=encode(host, goal["pixels"][None], visual_layout="native_contiguous")[0], root=tree)
                        save_pt(row_file, row)
                        rows.append(row)
                    save_pt(OUTPUT / "raw" / f"source{source}.pt", dict(source=source, split=split, goal=goal,
                            initial=initial, prefix=prefix, tree=raw_tree, planner_records=planner.records))
                    def costs(node):
                        return [node["terminal_cost"]] if "terminal_cost" in node else [x for child in node["children"] for x in costs(child)]
                    values = [0.] if tree is None else costs(tree)
                    summary = dict(source=source, split=split, prefix_hit=prefix_hit, tree_collected=tree is not None,
                                   leaf_costs=values, mixed_terminal=min(values) != max(values),
                                   seconds=time.perf_counter() - source_began, solves=len(planner.records), resource=check_resources())
                    write_json(summary_file, summary)
                    summaries.append(summary)
                    packet = dict(schema=frozen["schema"], task="fourroom", protocol=frozen, meta=frozen, rows=rows,
                                  fit=[r for r in rows if r["split"] == "fit"], dev=[r for r in rows if r["split"] == "dev"])
                    save_pt(OUTPUT / "REAL_TREE_DATA.pt", packet)
                    write_json(OUTPUT / "COLLECTION.json", dict(status="running", by_source=summaries, seconds=time.perf_counter() - began))
                    print(json.dumps(dict(event="source_done", **summary)), flush=True)
            except PauseRequested:
                write_json(OUTPUT / "COLLECTION.json", dict(status="paused", by_source=summaries,
                                                             seconds=time.perf_counter() - began))
                return
            except BaseException as error:
                write_json(OUTPUT / "FAILURE.json", dict(source=source, error=type(error).__name__, message=str(error),
                          traceback=traceback.format_exc(), resource=check_resources()))
                raise
            finally:
                if env is not None:
                    env.close()
                if world is not None:
                    world.close()
    write_json(OUTPUT / "COLLECTION.json", dict(status="complete", by_source=summaries, seconds=time.perf_counter() - began))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-case", choices=("fourroom_native130", "fourroom_event50"), default="fourroom_native130")
    parser.add_argument("--stage", choices=("fit", "dev"), default="fit")
    args = parser.parse_args()
    if args.protocol_case == "fourroom_event50":
        collect_recovery(args.stage)
    else:
        main()
