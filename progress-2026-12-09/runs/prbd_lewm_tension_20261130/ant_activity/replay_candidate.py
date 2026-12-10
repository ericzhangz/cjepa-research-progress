"""Prelocked raw235 Ant physical candidate diagnostic, without Torch/rendering."""
import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import traceback

import h5py
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE/"replay_candidate_protocol.json").read_text())


def clean(value):
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def save(name, value):
    path = HERE/name
    if not path.name.startswith("replay_candidate"):
        raise ValueError("Output outside the declared artifact prefix")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(clean(value), indent=2, allow_nan=False)+"\n")


def load_material():
    path = HERE/PROTOCOL["data_filename"]
    records = {}
    with h5py.File(path, "r") as data:
        goals = np.stack([data[f"goals/{i}/sampled_xy"][0] for i in PROTOCOL["goal_source_episodes"]])
        assert goals.shape == (32, 2) and np.isfinite(goals).all()
        for episode_id in PROTOCOL["episodes"]:
            e = data[f"episodes/{episode_id}"]
            indices = e["raw_indices"][:]
            np.testing.assert_array_equal(indices, np.arange(0, 351, 5))
            np.testing.assert_array_equal(e["raw_source_step_idx"][:].reshape(-1), np.arange(351))
            np.testing.assert_array_equal(e["raw_source_ep_idx"][:].reshape(-1), np.full(351, episode_id))
            native = int(np.flatnonzero(indices == 235)[0])
            actions = e["raw_actions"][235:350]
            np.testing.assert_array_equal(actions, e["actions"][native:native+23].reshape(115, 8))
            qpos, qvel = e["qpos"][native:], e["qvel"][native:]
            xy = e["raw_xy"][:]
            np.testing.assert_array_equal(qpos[:, :2], xy[235:351:5])
            assert qpos.shape == (24, 15) and qvel.shape == (24, 14) and actions.shape == (115, 8)
            assert all(np.isfinite(x).all() for x in (qpos, qvel, xy, actions))
            assert (np.abs(actions) <= 1).all(), "Do not clip out-of-bound original controls"
            records[episode_id] = dict(episode_id=episode_id, source_offset=int(e.attrs["source_offset"]),
                qpos=qpos, qvel=qvel, raw_xy=xy, actions=actions, native_index=native)
    preflight = dict(schema="raw235_candidate_preflight", protocol=PROTOCOL,
        source_cache=dict(path=str(path), bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns),
        roots=[dict(episode_id=i, root_raw=235, native_index=records[i]["native_index"],
            source_root_row=records[i]["source_offset"]+235, qpos_shape=[15], qvel_shape=[14],
            factual_action_shape=[115, 8], first_outgoing_action=records[i]["actions"][0].tolist(),
            last_outgoing_action=records[i]["actions"][-1].tolist(),
            step_episode_xy_native_block_alignment_verified=True) for i in PROTOCOL["episodes"]],
        distinct_candidate_sequences=not np.array_equal(records[48]["actions"], records[49]["actions"]),
        goal_source_episodes=PROTOCOL["goal_source_episodes"], goal_xy=goals.tolist(),
        additional_source_fetch=False, torch_imported="torch" in sys.modules,
        physics_environments_constructed=0)
    assert not preflight["torch_imported"]
    old = HERE/"replay_candidate_preflight.json"
    if old.exists():
        assert json.loads(old.read_text()) == preflight, "Locked input material changed"
    else:
        save(old.name, preflight)
    return records, goals


def make_physics():
    import mujoco
    from ogbench.locomaze.maze import make_maze_env
    env = make_maze_env("ant", "maze", maze_type="medium", ob_type="states", render_mode=None,
                        terminate_at_goal=False, width=64, height=64, camera_name="back")
    env._goal_tol = 1.0  # Same value set by the official SWM AntMaze wrapper.
    assert (env.model.nq, env.model.nv, env.model.nu, env.frame_skip) == (15, 14, 8, 5)
    assert env.custom_renderer is None and not env.mujoco_renderer._viewers
    def forbidden_render(*args, **kwargs):
        raise RuntimeError("Rendering is forbidden in the physical replay diagnostic")
    env.render = forbidden_render
    assert "torch" not in sys.modules
    return env


def integration_state(env):
    import mujoco
    flag = mujoco.mjtState.mjSTATE_INTEGRATION
    value = np.empty(mujoco.mj_stateSize(env.model, flag), dtype=np.float64)
    mujoco.mj_getState(env.model, env.data, value, flag)
    return value


def run_path(env, state, actions, *, existing_renderer=None):
    import mujoco
    if env.custom_renderer is not existing_renderer or env._ob_type != "states":
        raise ValueError("Physical candidate replay requires state observations and no new render")
    mujoco.mj_setState(env.model, env.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(env.model, env.data)
    initial = integration_state(env)
    xy, qpos, qvel = [env.get_xy().copy()], [env.data.qpos.copy()], [env.data.qvel.copy()]
    error = None
    for step, action in enumerate(actions, start=1):
        try:
            env.step(action)
            xy.append(env.get_xy().copy())
            qpos.append(env.data.qpos.copy())
            qvel.append(env.data.qvel.copy())
            if not np.isfinite(qpos[-1]).all() or not np.isfinite(qvel[-1]).all():
                raise ArithmeticError(f"Nonfinite physics state after primitive control{step}")
        except BaseException as exc:
            error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
            break
    assert env.custom_renderer is existing_renderer and not env.mujoco_renderer._viewers
    return dict(initial_integration_state=initial, xy=np.asarray(xy), qpos=np.asarray(qpos), qvel=np.asarray(qvel),
                completed_controls=len(xy)-1, error=error)


def reproduction(path, record):
    n = len(path["xy"])
    xy_error = np.linalg.norm(path["xy"]-record["raw_xy"][235:235+n], axis=-1)
    offsets = np.arange(0, min(115, n-1)+1, 5)
    qp_error = np.max(np.abs(path["qpos"][offsets]-record["qpos"][:len(offsets)]), axis=-1)
    qv_error = np.max(np.abs(path["qvel"][offsets]-record["qvel"][:len(offsets)]), axis=-1)
    checkpoints = {}
    for offset in (0, 5, 115):
        index = np.flatnonzero(offsets == offset)
        checkpoints[str(offset)] = None if not len(index) else dict(raw=235+offset,
            xy_l2=float(xy_error[offset]), qpos_max_abs=float(qp_error[index[0]]), qvel_max_abs=float(qv_error[index[0]]))
    t = PROTOCOL["tolerances"]
    observed = dict(root_max_abs=max(float(qp_error[0]), float(qv_error[0]), float(xy_error[0])),
        short_xy_l2=float(xy_error[5]) if n > 5 else float("inf"),
        short_qpos_max_abs=checkpoints["5"]["qpos_max_abs"] if checkpoints["5"] else float("inf"),
        short_qvel_max_abs=checkpoints["5"]["qvel_max_abs"] if checkpoints["5"] else float("inf"),
        all_xy_l2_max=float(np.max(xy_error)), sampled_qpos_max_abs=float(np.max(qp_error)),
        sampled_qvel_max_abs=float(np.max(qv_error)))
    criteria = {name: dict(observed=value, limit=t[name], ratio=value/t[name],
                           passed=bool(np.isfinite(value) and value <= t[name])) for name, value in observed.items()}
    passed = path["completed_controls"] == 115 and path["error"] is None and all(c["passed"] for c in criteria.values())
    return dict(passed=passed, criteria=criteria, checkpoints=checkpoints, dense_xy_l2_errors=xy_error,
                native_offsets=offsets, native_qpos_max_abs_errors=qp_error, native_qvel_max_abs_errors=qv_error)


def outcomes(path, record, goals):
    result = []
    future = path["xy"][1:]
    valid = np.isfinite(future).all()
    for goal_id, goal in zip(PROTOCOL["goal_source_episodes"], goals):
        prefix_distance = np.linalg.norm(record["raw_xy"][1:236]-goal, axis=-1)
        prefix_hits = np.flatnonzero(prefix_distance <= 1)+1
        distances = np.linalg.norm(future-goal, axis=-1) if valid else np.array([])
        hits = np.flatnonzero(distances <= 1)+236
        first = int(prefix_hits[0]) if len(prefix_hits) else (int(hits[0]) if len(hits) else None)
        complete = path["completed_controls"] == 115 and path["error"] is None and valid
        result.append(dict(goal_source_episode_id=goal_id, goal_xy=goal.tolist(),
            settled_by_raw235=bool(len(prefix_hits)), first_prefix_hit_raw=int(prefix_hits[0]) if len(prefix_hits) else None,
            first_future_hit_raw=int(hits[0]) if len(hits) else None, future_hit_raw_indices=hits.tolist(),
            cumulative_success=True if first is not None else (False if complete else None),
            first_cumulative_hit_raw=first, future_observed_min_distance=float(distances.min()) if len(distances) else None,
            future_distance_clearance_from_radius=float(abs(distances.min()-1)) if len(distances) else None,
            within_5cm_radius_boundary_band=bool(abs(distances.min()-1) <= .05) if len(distances) else None,
            complete_raw350_record=complete))
    return result


def execute_root(episode_id, candidate, records, goals):
    import mujoco
    started = time.monotonic()
    donor = PROTOCOL["candidate_sources"][str(episode_id)][candidate]
    name = f"replay_candidate_ep{episode_id}_{candidate}.json"
    if (HERE/name).exists():
        raise FileExistsError("Preserve previous physical replay; do not rerun or overwrite")
    record = records[episode_id]
    env = None
    value = dict(schema=PROTOCOL["schema"], episode_id=episode_id, candidate=candidate,
        root_raw=235, action_source_episode=donor, action_rows=[235, 349], primitive_controls_requested=115,
        actions=records[donor]["actions"], goal_source_episodes=PROTOCOL["goal_source_episodes"],
        torch_imported=False, rendering=False, env_reset_calls=0, setup_physics_steps=0)
    try:
        if candidate == "crossed":
            factual = json.loads((HERE/f"replay_candidate_ep{episode_id}_factual.json").read_text())
            if not factual.get("reproduction", {}).get("passed", False):
                value.update(status="unmeasured_factual_replay_not_validated", physics_steps=0)
                save(name, value)
                return value
        env = make_physics()
        value["physics"] = dict(model_xml=str(env.fullpath), nq=env.model.nq, nv=env.model.nv, nu=env.model.nu,
            na=env.model.na, frame_skip=env.frame_skip, dt=float(env.dt), model_timestep=float(env.model.opt.timestep),
            solver=int(env.model.opt.solver), integrator=int(env.model.opt.integrator),
            solver_iterations=int(env.model.opt.iterations), solver_tolerance=float(env.model.opt.tolerance),
            observation_mode="states", single_goal_termination=False, goal_tolerance=env._goal_tol)
        if candidate == "factual":
            mujoco.mj_resetData(env.model, env.data)
            env.data.time = 235*env.dt
            env.set_state(record["qpos"][0], record["qvel"][0])
            state = integration_state(env)
        else:
            state = np.asarray(factual["canonical_initial_integration_state"], dtype=np.float64)
        value["canonical_initial_integration_state"] = state
        path = run_path(env, state, records[donor]["actions"])
        value.update(path=path, physics_steps=path["completed_controls"]*env.frame_skip,
                     outcomes=outcomes(path, record, goals))
        if candidate == "factual":
            value["reproduction"] = reproduction(path, record)
            value["status"] = "factual_replay_validated" if value["reproduction"]["passed"] else "factual_replay_not_validated"
        else:
            reference_initial = np.asarray(factual["path"]["initial_integration_state"], dtype=np.float64)
            assert np.array_equal(reference_initial, path["initial_integration_state"]), "Candidates did not start from the same full canonical state"
            value["same_initial_integration_state_max_abs"] = float(np.max(np.abs(reference_initial-path["initial_integration_state"])))
            value["status"] = "crossed_physics_complete" if path["completed_controls"] == 115 and path["error"] is None else "crossed_execution_failed"
            own_xy = np.asarray(factual["path"]["xy"])
            value["path_separation_0_5_115"] = {str(i): float(np.linalg.norm(path["xy"][i]-own_xy[i]))
                if i < len(path["xy"]) else None for i in (0, 5, 115)}
    except BaseException as error:
        value.update(status="execution_failed", exception=type(error).__name__+": "+str(error), traceback=traceback.format_exc())
    finally:
        if env is not None:
            assert env.custom_renderer is None and not env.mujoco_renderer._viewers
            env.close()
        value.update(seconds=time.monotonic()-started, process_memory=psutil.Process().memory_info()._asdict(),
            versions={name: importlib.metadata.version(name) for name in ("mujoco", "gymnasium", "ogbench", "numpy")},
            torch_imported="torch" in sys.modules)
        assert not value["torch_imported"]
    save(name, value)
    return value


def summary():
    result = dict(schema=PROTOCOL["schema"], roots=[], protocol=PROTOCOL)
    for episode_id in PROTOCOL["episodes"]:
        row = dict(episode_id=episode_id)
        for candidate in ("factual", "crossed"):
            path = HERE/f"replay_candidate_ep{episode_id}_{candidate}.json"
            row[candidate] = json.loads(path.read_text()) if path.exists() else None
        if row["factual"] and row["crossed"] and row["crossed"].get("outcomes"):
            comparisons = []
            for factual, crossed in zip(row["factual"]["outcomes"], row["crossed"]["outcomes"]):
                comparisons.append(dict(goal_source_episode_id=factual["goal_source_episode_id"],
                    settled_by_raw235=factual["settled_by_raw235"], factual=factual["cumulative_success"], crossed=crossed["cumulative_success"],
                    different_unsettled_outcome=not factual["settled_by_raw235"] and factual["cumulative_success"] != crossed["cumulative_success"]))
            row["goal_comparisons"] = comparisons
        result["roots"].append(row)
    (HERE/"replay_candidate_summary.json").write_text(json.dumps(clean(result), indent=2, allow_nan=False)+"\n", encoding="utf-8")
    lines = ["# Raw235 original Ant physical candidate diagnostic", "",
        "Factual reconstruction is checked against the unchanged recorded trajectory before crossed replay is allowed. "
        "Canonical qpos/qvel reconstruction does not recover unavailable source solver warm starts. "
        "Failure is a replay-compatibility result; tolerances/candidates/roots are not changed.", "",
        "|Root|Factual status|XY error at0/5/115 m|Crossed status|Different unsettled outcomes|",
        "|---|---|---|---|---|"]
    for row in result["roots"]:
        factual, crossed = row["factual"], row["crossed"]
        cp = factual.get("reproduction", {}).get("checkpoints", {}) if factual else {}
        errors = [cp[str(i)]["xy_l2"] if cp.get(str(i)) else None for i in (0, 5, 115)]
        lines.append(f"|ep{row['episode_id']}/raw235|{factual['status'] if factual else 'unmeasured'}|{errors}|"
            f"{crossed['status'] if crossed else 'unmeasured'}|{sum(c['different_unsettled_outcome'] for c in row.get('goal_comparisons', [])) if crossed and crossed.get('outcomes') else 'unmeasured'}|")
    lines += ["", "Every per-root JSON preserves original control provenance, physical states, full goal list, prefix settlement, "
        "exact hit times, all frozen error criteria/ratios and runtime. No rendering, Torch, optimization, candidate search "
        "or50-task evaluation is performed. Raw235 is not a new activity start: the same factual prefix raw1..235 and "
        "original350-step deadline apply to both candidates."]
    (HERE/"replay_candidate_REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "factual", "crossed"), default="preflight")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    records, goals = load_material()
    if args.stage == "preflight":
        print("preflight passed: ep48/49 raw235, both115x8 controls and32goals available; physics not constructed", flush=True)
        return 0
    if not args.execute:
        raise RuntimeError("Physical execution needs explicit --execute after the root's go-ahead")
    for episode_id in PROTOCOL["episodes"]:
        result = execute_root(episode_id, args.stage, records, goals)
        print(json.dumps(clean(dict(episode_id=episode_id, stage=args.stage, status=result["status"],
            checkpoints=result.get("reproduction", {}).get("checkpoints"), seconds=result.get("seconds")))), flush=True)
    summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
