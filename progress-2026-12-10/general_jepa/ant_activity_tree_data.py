"""Collect a bounded real two-decision AntMaze tree using the released planner.

Both decisions use genuine adaptive-H23/last2 full-fusion LeWM menus and commit two
five-control blocks.  After the second decision the selected plan is finished,
then a frozen recorded source tape continues to raw350.  This is an explicitly
hybrid learning diagnostic, not an official closed-loop benchmark evaluation.
"""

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
RUNTIME = ROOT / "runs/prbd_lewm_tension_20261130/ant_activity"
SOURCE = RUNTIME / "ant_activity_assignment.h5"
GOALS = RUNTIME / "ant_activity_extension.h5"
OUTPUT = ROOT / "general_jepa/results/ant_incremental_20261210/real_tree"
STRIDE, COMMIT, HORIZON, QUERY, DEADLINE = 5, 2, 23, 50, 350
SPLIT = {"fit": [50, 51], "dev": [62]}
REFERENCE_SPLIT = {"fit": [50, 52], "dev": [64]}
SEEDS = (42, 43)


def planning_horizon(raw):
    """The released adaptive schedule, configured at H23 and replanning10."""
    author = RUNTIME.parent / "benchmark_runtime/H-JEPA"
    if str(author) not in sys.path:
        sys.path.insert(0, str(author))
    from stable_worldmodel.solver.solver import get_planning_horizon

    return get_planning_horizon(configured_horizon=HORIZON,
                                replanning_interval=COMMIT * STRIDE,
                                steps_taken=raw, eval_budget=DEADLINE)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def protocol(reference=False):
    split = REFERENCE_SPLIT if reference else SPLIT
    value = dict(
        schema="ant_real_activity_tree_v1", task="ant", source_split=split,
        source_file=str(SOURCE), goal_file=str(GOALS), goal_rule="goal_id=10+source-50",
        raw_query=QUERY, raw_deadline=DEADLINE, stride_raw=STRIDE,
        commit_raw=COMMIT * STRIDE, horizon_blocks=HORIZON, cost_last_n=2,
        query_raw=QUERY, deadline_raw=DEADLINE, stride=STRIDE, horizon=HORIZON,
        decisions=2, menu_size=2, fit_sources=split["fit"], dev_sources=split["dev"],
        actual_horizon_by_raw={str(raw): planning_horizon(raw) for raw in (50, 60)},
        native_history_frames=1, decision_raw=[50, 60], branching=[2, 2],
        goal="actual archived RGB and native27D proprio encoded jointly into384D",
        score="released JEPA.criterion: squared error SUM over final2 blocks and384 coordinates",
        menus="two independently seeded original GradientSolver selected adaptive-H23 plans at each actual node",
        candidate_definition="two native planner calls using current actual RGB/proprio and declared full goal only",
        planner=dict(seeds=list(SEEDS), samples_per_call=2, action_gradient_iterations=1,
                     optimizer="AdamW", learning_rate=.3, model_device="cpu"),
        command_semantics="original inverse-normalized command passed to AntEnv.step; native XML actuator limits",
        post_second_policy="finish selected second adaptive plan, then same source frozen tape to raw350",
        fixed_leaf_continuation="finish selected second native plan, then source frozen tape to raw350",
        tape_information="recorded future controls are an offline frozen controller, never an online perception input",
        success="any real post-control XY within1m of declared goal during raw1..350; raw0 excluded",
        after_success="continue real diagnostic trajectory to raw350; cumulative success retained",
        source_selection="first2 prior fit sources and first prior dev source, fixed before new outcomes",
        scope="real source-disjoint two-decision hybrid diagnostic; reduced search, not official50-task evaluation",
    )
    if reference:
        value.update(goal_file=str(SOURCE), goal_rule="same source fixed raw350 endpoint; hindsight goal",
                     goal="actual same-frame archived raw350 RGB and native27D proprio jointly encoded384D",
                     menus="recorded source reference tape plus one original seed42 GradientSolver selected plan",
                     candidate_definition="candidate0 offline reference tape, candidate1 native seed42; both exact scheduled horizons",
                     source_selection="first2 prior fit and first prior dev source with archived raw350 endpoint more than1m from every raw1..50 position",
                     hindsight_goal=True,
                     reference_eligibility={"50": 2.144385816417119, "52": 2.686876844460074,
                                            "64": 3.3533038931310672})
        value["planner"]["seeds"] = [42]
    return value


def restore(env, state):
    import mujoco

    from replay_candidate import integration_state

    mujoco.mj_setState(env.model, env.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(env.model, env.data)
    np.testing.assert_array_equal(integration_state(env), state)


def run_controls(env, controls, goal):
    from collect_activity_support import execute, observe

    positions, success, images, bodies = [], [], [], []
    for index, command in enumerate(controls, 1):
        xy, hit = execute(env, command, goal)
        positions.append(xy)
        success.append(hit)
        if index % STRIDE == 0:
            image, body = observe(env)
            images.append(image)
            bodies.append(body)
    return dict(xy=np.asarray(positions), success=np.asarray(success, dtype=bool),
                pixels=np.asarray(images), proprio=np.asarray(bodies))


def native_menu(host, rgb, proprio, goal_rgb, goal_proprio, raw, seeds=SEEDS):
    """Use original optimizer/cost; only current public observation and goal enter."""
    import gymnasium as gym
    from sklearn.preprocessing import StandardScaler
    from stable_worldmodel.policy import PlanConfig
    from stable_worldmodel.solver import GradientSolver

    with torch.no_grad():
        current, _ = host.encode_rgb(rgb[None], proprio[None])
        goal, _ = host.encode_rgb(goal_rgb[None], goal_proprio[None])
        pixels = host.preprocess_rgb(rgb[None])[:, None]
        goal_pixels = host.preprocess_rgb(goal_rgb[None])[:, None]
    action_process = StandardScaler()
    action_process.mean_ = host.action_mean.cpu().numpy()
    action_process.scale_ = host.action_std.cpu().numpy()
    config = PlanConfig(horizon=HORIZON, receding_horizon=COMMIT,
                        action_block=STRIDE, cost_last_n=2)
    horizon = planning_horizon(raw)
    commands, normalized, costs, records = [], [], [], []
    for seed in seeds:
        solver = GradientSolver(host.model, n_steps=1, num_samples=2, batch_size=1,
                                device="cpu", seed=seed, optimizer_cls=torch.optim.AdamW,
                                optimizer_kwargs={"lr": .3})
        solver.configure(action_space=gym.spaces.Box(-1., 1., shape=(1, 8), dtype=np.float32),
                         n_envs=1, config=config)
        info = dict(pixels=pixels, proprio=host.normalize_proprio(proprio[None])[:, None],
                    goal=goal_pixels, goal_proprio=host.normalize_proprio(goal_proprio[None])[:, None],
                    embed_0=current[:, None], goal_embed_0=goal[:, None], cost_last_n=2)
        output = solver.solve(info, planning_horizon=horizon, steps_taken=raw, eval_budget=DEADLINE)
        selected = output["actions"][0].cpu().numpy().copy()
        if selected.shape != (horizon, 40):
            raise ValueError("The released native planner changed its adaptive-H23 packed action axes")
        raw_controls = action_process.inverse_transform(selected.reshape(-1, 8).copy())
        packed = host.pack_actions(raw_controls[None]).cpu().numpy()[0]
        np.testing.assert_allclose(packed, selected, atol=3e-6, rtol=0)
        with torch.no_grad():
            value = host.model.get_cost(info, torch.from_numpy(selected[None, None]))
        commands.append(raw_controls)
        # Store the representation actually delivered after inverse normalization.
        normalized.append(packed)
        costs.append(float(value.reshape(-1)[0]))
        records.append(solver.solve_records[-1])
    if any(parameter.grad is not None for parameter in host.model.parameters()):
        raise AssertionError("The frozen released planner acquired model gradients")
    return np.stack(commands), np.stack(normalized), np.asarray(costs), records


def supplied_menu(host, rgb, body, goal_rgb, goal_body, source, raw, reference):
    menu = native_menu(host, rgb, body, goal_rgb, goal_body, raw,
                       seeds=(42,) if reference else SEEDS)
    if not reference:
        return menu
    commands, normalized, costs, records = menu
    reference_controls = source["raw_actions"][raw:raw + STRIDE * planning_horizon(raw)]
    reference_actions = host.pack_actions(reference_controls[None]).cpu().numpy()[0]
    with torch.no_grad():
        current, _ = host.encode_rgb(rgb[None], body[None])
        goal, _ = host.encode_rgb(goal_rgb[None], goal_body[None])
        cost = host.model.get_cost(dict(pixels=host.preprocess_rgb(rgb[None])[:, None],
                                       embed_0=current[:, None], goal_embed_0=goal[:, None], cost_last_n=2),
                                   torch.from_numpy(reference_actions[None, None]))
    return (np.concatenate((reference_controls[None], commands)),
            np.concatenate((reference_actions[None], normalized)),
            np.concatenate(([float(cost.reshape(-1)[0])], costs)),
            [dict(kind="offline_frozen_source_reference", raw=raw), *records])


def collect_root(env, host, source, goal_record, reference=False):
    import mujoco
    from collect_activity_support import observe
    from replay_candidate import integration_state

    goal_rgb, goal_body = goal_record["pixels"][0], goal_record["proprio"][0]
    goal_xy = goal_record["sampled_xy"][0]
    mujoco.mj_resetData(env.model, env.data)
    env.set_state(source["qpos"][0], source["qvel"][0])
    env.cur_goal_xy = goal_xy.copy()
    initial_rgb, initial_body = observe(env)
    prefix = run_controls(env, source["raw_actions"][:QUERY], goal_xy)
    prefix_rgb = np.concatenate((initial_rgb[None], prefix["pixels"]))
    prefix_body = np.concatenate((initial_body[None], prefix["proprio"]))
    prefix_xy = np.concatenate((source["raw_xy"][:1], prefix["xy"]))
    prefix_error = float(np.linalg.norm(prefix_xy - source["raw_xy"][:QUERY + 1], axis=-1).max())
    prefix_mae = float(np.abs(prefix_rgb.astype(float) - source["pixels"][:len(prefix_rgb)]).mean((1, 2, 3)).max())
    if prefix_error > .05 or prefix_mae > 1.:
        raise ValueError(f"Recorded initial-source replay is inaccurate: XY={prefix_error}, RGB={prefix_mae}")
    root_state = integration_state(env)
    first_raw, first_actions, first_cost, first_records = supplied_menu(
        host, prefix_rgb[-1], prefix_body[-1], goal_rgb, goal_body, source, QUERY, reference)
    # Planner work must have no physical side effect.
    np.testing.assert_array_equal(integration_state(env), root_state)
    first_edges, second_raw, second_actions, second_costs, second_records = [], [], [], [], []
    child_states, leaves = [], []
    for first in range(2):
        restore(env, root_state)
        edge = run_controls(env, first_raw[first, :COMMIT * STRIDE], goal_xy)
        state = integration_state(env)
        raw, actions, costs, records = supplied_menu(
            host, edge["pixels"][-1], edge["proprio"][-1], goal_rgb, goal_body, source, 60, reference)
        np.testing.assert_array_equal(integration_state(env), state)
        first_edges.append(edge)
        child_states.append(state)
        second_raw.append(raw)
        second_actions.append(actions)
        second_costs.append(costs)
        second_records.append(records)
        family = []
        for second in range(2):
            restore(env, state)
            # A selected native plan is frozen after the second decision.
            end_of_plan = 60 + len(raw[second])
            controls = np.concatenate((raw[second], source["raw_actions"][end_of_plan:DEADLINE]))
            if controls.shape != (DEADLINE - 60, 8):
                raise ValueError("The frozen hybrid continuation does not reach raw350")
            leaf = run_controls(env, controls, goal_xy)
            leaf["controls"] = controls
            family.append(leaf)
        leaves.append(family)
    arrays = dict(
        prefix_pixels=prefix_rgb, prefix_proprio=prefix_body,
        prefix_actions=source["raw_actions"][:QUERY], prefix_xy=prefix_xy,
        prefix_success=prefix["success"], goal_pixels=goal_rgb, goal_proprio=goal_body, goal_xy=goal_xy,
        root_integration_state=root_state, child_integration_state=np.stack(child_states),
        first_raw_actions=first_raw, first_actions=first_actions, first_native_cost=first_cost,
        second_raw_actions=np.stack(second_raw), second_actions=np.stack(second_actions),
        second_native_cost=np.stack(second_costs),
    )
    for key in ("xy", "success", "pixels", "proprio"):
        arrays["first_edge_" + key] = np.stack([edge[key] for edge in first_edges])
    for key in ("xy", "success", "pixels", "proprio", "controls"):
        arrays["leaf_" + key] = np.asarray([[leaf[key] for leaf in family] for family in leaves])
    # An independent exact-state replay checks the complete physical controller.
    restore(env, root_state)
    replay_controls = np.concatenate((first_raw[0, :10], leaves[0][0]["controls"]))
    repeated = run_controls(env, replay_controls, goal_xy)
    expected_xy = np.concatenate((first_edges[0]["xy"], leaves[0][0]["xy"]))
    expected_body = np.concatenate((first_edges[0]["proprio"], leaves[0][0]["proprio"]))
    expected_rgb = np.concatenate((first_edges[0]["pixels"], leaves[0][0]["pixels"]))
    np.testing.assert_array_equal(repeated["xy"], expected_xy)
    np.testing.assert_array_equal(repeated["proprio"], expected_body)
    difference = np.abs(repeated["pixels"].astype(np.int16) - expected_rgb.astype(np.int16))
    if difference.max() > 1:
        raise ValueError("Repeated exact-state branch render differs by more than one8bit level")
    check = dict(prefix_max_xy_error=prefix_error, prefix_max_rgb_mae=prefix_mae,
                        full300_control_repeat_xy_exact=True, full300_control_repeat_proprio_exact=True,
                        repeat_rgb_max_ulp=int(difference.max()), repeat_rgb_different=int(np.count_nonzero(difference)),
                        native_solver_records=[first_records, *second_records])
    if reference:
        reference_xy = np.concatenate((prefix_xy, first_edges[0]["xy"], leaves[0][0]["xy"]))
        reference_body = np.concatenate((prefix_body, first_edges[0]["proprio"], leaves[0][0]["proprio"]))
        reference_rgb = np.concatenate((prefix_rgb, first_edges[0]["pixels"], leaves[0][0]["pixels"]))
        check.update(reference_full_source_tape_exact=True,
                     reference_source_xy_max_error=float(np.linalg.norm(reference_xy - source["raw_xy"][:351], axis=-1).max()),
                     reference_source_proprio_max_abs=float(np.abs(reference_body - source["proprio"][:71]).max()),
                     reference_source_rgb_max_mae=float(np.abs(reference_rgb.astype(float) - source["pixels"][:71]).mean((1, 2, 3)).max()),
                     reference_actual_endpoint_goal_distance=float(np.linalg.norm(reference_xy[-1] - goal_xy)))
        np.testing.assert_array_equal(replay_controls, source["raw_actions"][QUERY:DEADLINE])
    return arrays, check


@torch.no_grad()
def encoded_row(host, archive, source_id, split, reference=False):
    def encode(rgb, body):
        shape = rgb.shape[:-3]
        images, proprio = rgb.reshape(-1, 64, 64, 3), body.reshape(-1, 27)
        latent = torch.cat([host.encode_rgb(images[i:i + 16], proprio[i:i + 16])[0].cpu()
                            for i in range(0, len(images), 16)])
        return latent.reshape(*shape, 384)

    history = encode(archive["prefix_pixels"], archive["prefix_proprio"])
    goal = encode(archive["goal_pixels"][None], archive["goal_proprio"][None])[0]
    first = encode(archive["first_edge_pixels"], archive["first_edge_proprio"])
    later = encode(archive["leaf_pixels"], archive["leaf_proprio"])
    first_actions = torch.from_numpy(archive["first_actions"].copy())
    second_actions = torch.from_numpy(archive["second_actions"].copy())
    root_horizon, child_horizon = planning_horizon(50), planning_horizon(60)
    actual = torch.zeros(2, root_horizon, 384)
    actual[:, :COMMIT] = first
    mask = torch.zeros(2, root_horizon, dtype=torch.bool)
    mask[:, :COMMIT] = True
    children, successes = [], []
    prefix_hit = bool(archive["prefix_success"].any())
    for i in range(2):
        leaves, hits = [], []
        for j in range(2):
            all_hits = np.concatenate((archive["prefix_success"], archive["first_edge_success"][i],
                                       archive["leaf_success"][i, j]))
            positive = np.flatnonzero(all_hits) + 1
            hit = bool(len(positive))
            hits.append(hit)
            leaves.append(dict(edge_actions=second_actions[i, j, :COMMIT].clone(),
                               edge_observations=later[i, j, :COMMIT].clone(),
                               terminal_cost=float(not hit), success=hit,
                               first_hit_raw=int(positive[0]) if hit else -1,
                               raw_time=70, continuation_actual=later[i, j, COMMIT:].clone()))
        successes.append(hits)
        children.append(dict(raw_time=60, edge_actions=first_actions[i, :COMMIT].clone(),
                             edge_observations=first[i].clone(), candidate_actions=second_actions[i],
                             candidate_actual=later[i, :, :child_horizon].clone(),
                             candidate_observed=torch.ones(2, child_horizon, dtype=torch.bool), children=leaves))
    return dict(source=source_id, split=split, goal_id=source_id if reference else 10 + source_id - 50,
                goal_raw=350 if reference else 0, hindsight_goal=reference, raw_query=QUERY,
                raw_deadline=DEADLINE, history_latents=history,
                history_actions=host.pack_actions(archive["prefix_actions"][None]).cpu()[0],
                goal=goal, prefix_hit=prefix_hit,
                root=dict(raw_time=50, candidate_actions=first_actions,
                          candidate_actual=actual, candidate_observed=mask, children=children),
                true_success=torch.tensor(successes, dtype=torch.bool))


def validate_raw(archive):
    """Independently derive saved outcome flags from all real recorded XY."""
    goal = archive["goal_xy"]
    for label, xy in (("prefix", archive["prefix_xy"][1:]),
                      ("first_edge", archive["first_edge_xy"]), ("leaf", archive["leaf_xy"])):
        np.testing.assert_array_equal(archive[label + "_success"], np.linalg.norm(xy - goal, axis=-1) <= 1.)
    child_raw = STRIDE * planning_horizon(60)
    np.testing.assert_array_equal(archive["leaf_controls"][:, :, :child_raw], archive["second_raw_actions"])
    suffix = archive["leaf_controls"][:, :, child_raw:]
    np.testing.assert_array_equal(suffix, np.broadcast_to(suffix[0, 0], suffix.shape))
    hit = (archive["leaf_success"].any(-1) | archive["first_edge_success"].any(-1)[:, None]
           | archive["prefix_success"].any())
    return dict(success=hit.tolist(), checked_post_control_positions=int(
        archive["prefix_success"].size + archive["first_edge_success"].size + archive["leaf_success"].size),
                second_plan_prefix_matches=True, common_frozen_suffix_matches=True)


def validate(rows):
    summary = []
    for row in rows:
        root = row["root"]
        if row["goal"].shape != (384,) or row["history_latents"].shape != (11, 384):
            raise ValueError("Expected genuine native full-fusion goal and real raw0..50 prefix")
        for node in [root, *root["children"]]:
            horizon = planning_horizon(node["raw_time"])
            if (node["candidate_actions"].shape != (2, horizon, 40)
                    or node["candidate_actual"].shape != (2, horizon, 384)
                    or node["candidate_observed"].shape != (2, horizon)):
                raise ValueError("Invalid native adaptive-H23 tree axes")
            for candidate, child in enumerate(node["children"]):
                torch.testing.assert_close(child["edge_actions"], node["candidate_actions"][candidate, :COMMIT],
                                           atol=0, rtol=0)
                torch.testing.assert_close(child["edge_observations"], node["candidate_actual"][candidate, :COMMIT],
                                           atol=0, rtol=0)
        for child in root["children"]:
            for leaf in child["children"]:
                if leaf["terminal_cost"] != float(not leaf["success"]):
                    raise ValueError("Terminal cost differs from actual raw350 cumulative success")
        hits = row["true_success"]
        summary.append(dict(source=row["source"], split=row["split"], goal_id=row["goal_id"],
                            success_by_first_second=hits.tolist(), successes=int(hits.sum()),
                            prefix_hit=row["prefix_hit"], mixed_terminal=bool(hits.any() and (~hits).any())))
    return dict(status="PASSED", roots=len(rows), leaves=4 * len(rows),
                source_split={split: [row["source"] for row in rows if row["split"] == split]
                              for split in ("fit", "dev")}, by_source=summary,
                mixed_roots=sum(row["mixed_terminal"] for row in summary),
                observed_candidate_blocks_per_root=4 + 2 * 2 * planning_horizon(60))


def collect(output, reference=False):
    import h5py

    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path.insert(0, str(RUNTIME))
    from ant_host import AntHost
    from ogbench.locomaze.maze import make_maze_env
    from torch.nn.attention import SDPBackend, sdpa_kernel

    frozen = protocol(reference)
    if output.exists():
        # A failed preflight before the first branch has no acquired outcomes.
        if (set(path.name for path in output.iterdir()) != {"PROTOCOL.json", "raw"}
                or any((output / "raw").iterdir())
                or json.loads((output / "PROTOCOL.json").read_text(encoding="utf-8")) != frozen):
            raise FileExistsError("Preserve an existing acquired tree or a different frozen protocol")
    else:
        output.mkdir(parents=True)
        (output / "raw").mkdir()
        write_json(output / "PROTOCOL.json", frozen)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    began = time.perf_counter()
    host = AntHost("cpu")
    env = make_maze_env("ant", "maze", maze_type="medium", ob_type="pixels", render_mode=None,
                        width=64, height=64, camera_name="back", terminate_at_goal=False)
    env._ob_type, env._goal_tol = "states", 1.
    rows, checks = [], []
    try:
        with h5py.File(SOURCE) as sources, h5py.File(GOALS) as goals, sdpa_kernel(SDPBackend.MATH):
            for split, ids in frozen["source_split"].items():
                for source_id in ids:
                    goal_id = 10 + source_id - 50
                    source = sources[f"episodes/{source_id}"]
                    goal = goals[f"goals/{goal_id}"]
                    if not source.attrs["complete"] or not goal.attrs["complete"]:
                        raise ValueError("Required authentic Ant observations are incomplete")
                    if reference:
                        goal = {key: source[key][70:71] for key in ("pixels", "proprio", "sampled_xy")}
                        distance = np.linalg.norm(source["raw_xy"][1:51] - goal["sampled_xy"][0], axis=-1).min()
                        if distance <= 1.:
                            raise ValueError("A predefined hindsight source violates pre-root nonhit eligibility")
                    arrays, check = collect_root(env, host, source, goal, reference)
                    check["raw_label_audit"] = validate_raw(arrays)
                    raw_file = output / "raw" / f"source{source_id}.npz"
                    with raw_file.open("xb") as stream:
                        np.savez_compressed(stream, **arrays)
                    row = encoded_row(host, arrays, source_id, split, reference)
                    rows.append(row)
                    check.update(source=source_id, split=split, raw_file=str(raw_file))
                    checks.append(check)
                    write_json(output / f"SOURCE_{source_id}.json", check)
                    print(json.dumps(dict(source=source_id, split=split, leaves=4,
                                          success=row["true_success"].tolist(),
                                          seconds=time.perf_counter() - began)), flush=True)
    finally:
        if env.custom_renderer is not None:
            env.custom_renderer.close()
        env.close()
    result = validate(rows)
    result.update(seconds=time.perf_counter() - began, gpu_used=False, optimizer_steps=0,
                  exact_snapshot_restores=True, repeat_checks=checks)
    for row in rows:
        for node in [row["root"], *row["root"]["children"]]:
            node["actual"] = node["candidate_actual"]
            node["observed"] = node["candidate_observed"]
    packet = dict(schema=frozen["schema"], task="ant", meta=frozen, protocol=frozen, rows=rows,
                  fit=[row for row in rows if row["split"] == "fit"],
                  dev=[row for row in rows if row["split"] == "dev"])
    dataset = output / "REAL_TREE_DATA.pt"
    with dataset.open("xb") as stream:
        torch.save(packet, stream)
    saved = torch.load(dataset, weights_only=True, map_location="cpu")
    validate(saved["fit"] + saved["dev"])
    write_json(output / "VALIDATION.json", result)
    report = (
        "# Real AntMaze two-decision hybrid collection\n\n"
        f"Collected {len(rows)} source-disjoint roots and {4 * len(rows)} actual raw350 outcomes. "
        f"Source split {frozen['source_split']} and goal rule {frozen['goal_rule']} were fixed before collection. "
        "Full384D goal facts and released adaptive-H23/last2 scoring are preserved. "
        f"Candidate definition: {frozen['candidate_definition']}. Search uses2 samples and1 iteration per native call.\n\n"
        "At raw50 choose a candidate and execute two5-control blocks, receiving actual RGB/proprio at raw55/60. "
        "At each actual raw60 root generate a new native adaptive-horizon menu and make the second choice. "
        "Finish that selected plan, then execute the same source frozen tape through raw350. "
        "Every leaf is a real physical trajectory. The final controller is an explicit offline frozen hybrid; "
        "this collection is not a full closed-loop or official50-task benchmark result.\n\n"
        f"Mixed roots: {result['mixed_roots']}/{len(rows)}. All assigned roots and leaves are retained, "
        "including constant outcome menus. Terminal costs use actual post-control success through raw350. "
        "No weights were updated. Snapshot restores include the complete MuJoCo integration state, "
        "and one full300-control path per root was independently repeated with exact XY and proprio.\n"
    )
    if reference:
        report += "\nThe reference control tapes exactly match their archived source tapes. "
        report += "A qpos/qvel-only initial reset does not recreate every archived integration variable: "
        report += "; ".join(
            f"source{check['source']} full-source maximum XY error {check['reference_source_xy_max_error']:.6g}m, "
            f"actual endpoint goal distance {check['reference_actual_endpoint_goal_distance']:.6g}m"
            for check in checks)
        report += ". Labels and encoded targets come from the new actual trajectories, including any source mismatch.\n"
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(dict(output=str(dataset), **{key: value for key, value in result.items()
                                                if key != "repeat_checks"})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--reference-coverage", action="store_true")
    args = parser.parse_args()
    collect(args.output, args.reference_coverage)


if __name__ == "__main__":
    main()
