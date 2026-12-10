"""Execute bounded, source-disjoint PushT fit branches through global raw50.

Reuse the published PhysiCalWorld simulator and the archived eight-candidate
menus. No model, planner, fitting, outcome-based source selection, or synthetic
success labels are used. Run with the existing camera Python from the repo root.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/prbd_lewm_tension_20261130"
SOURCE = ROOT / "runs/prbd_current_frame_read_20261124"
TRAJECTORIES = WORK / "full_trajectories"
MENUS = WORK / "activity_jepa_anchored_geometry_20261206/independent_branches_20261206"
DEFAULT_OUTPUT = ROOT / "general_jepa/results/pusht_actual_activity_branches_20261209"
STRIDE, DEADLINE, CANDIDATES = 5, 50, 8
CONDITIONS = ("nominal", "persistent_08", "axis_switch_30")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def success(goal, state):
    joint = float(np.linalg.norm(goal[:4] - state[:4]))
    angle = abs(float((goal[4] - state[4] + np.pi) % (2 * np.pi) - np.pi))
    return joint < 20 and angle < np.pi / 9


def gains(condition, raw):
    if condition == "nominal" or raw < 10:
        return np.ones(2, dtype=np.float32)
    if condition == "persistent_08":
        return np.full(2, 0.8, dtype=np.float32)
    if condition == "axis_switch_30":
        return np.asarray((0.8, 1.0) if raw < 30 else (1.0, 0.8), dtype=np.float32)
    raise ValueError(f"Unknown execution condition {condition!r}")


def pack(actions, mean, std):
    values = np.asarray(actions, dtype=np.float32)
    if values.shape[-2:] != (STRIDE, 2):
        raise ValueError("Expected chronological five-control blocks")
    return ((values - mean) / std).reshape(*values.shape[:-2], STRIDE * 2)


def outcome(flags, prefix_flags):
    hits = np.flatnonzero(flags)
    return dict(prefix_hit=bool(prefix_flags.any()), candidate_hit=bool(flags.any()),
                final_success=bool(flags[-1]), first_success_offset=int(hits[0] + 1) if len(hits) else -1,
                future_occupancy=float(flags.mean()))


def source_selection(limit):
    original = json.loads((TRAJECTORIES / "manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((MENUS / "PROTOCOL.json").read_text(encoding="utf-8"))
    if protocol["fit_episode_ids"] != original["fit_episode_ids"]:
        raise ValueError("The archived fit menu and source manifest disagree")
    excluded_path = ROOT / "general_jepa/results/stage0/pusht_development_sources.npz"
    directional_path = ROOT / "general_jepa/results/zero_drift_additive_potential_20261208/pusht/DIRECTIONAL_EXECUTION_BRANCHES.npz"
    with np.load(excluded_path, allow_pickle=False) as data:
        excluded = set(map(int, data["source_ids"]))
    with np.load(directional_path, allow_pickle=False) as data:
        directional = set(map(int, data["source_ids"]))
    checked = set(map(int, original["check_episode_ids"]))
    excluded |= directional | checked
    eligible = [int(source) for source in original["fit_episode_ids"] if int(source) not in excluded]
    if limit < 1 or limit > len(eligible):
        raise ValueError(f"Need source-limit between 1 and {len(eligible)}")
    selected = eligible[:limit]
    if set(selected) & excluded:
        raise AssertionError("A held-out source entered the fit collection")
    return selected, protocol, dict(
        source_archive=str((SOURCE / "official_pusht_train_shard_00.tar").relative_to(ROOT)),
        source_index_scope="PhysiCalWorld shard_00 episode IDs",
        original_fit_sources=original["fit_episode_ids"], eligible_fit_sources=eligible,
        selected_fit_sources=selected, excluded_same_asset_sources=sorted(excluded),
        excluded_stage0_manifest=str(excluded_path.relative_to(ROOT)),
        excluded_directional_manifest=str(directional_path.relative_to(ROOT)),
        original_check_sources=sorted(checked),
        overlap_with_excluded=[],
        other_evaluation_asset="general_jepa/assets/pusht_expert_val.h5 (H-JEPA released validation)",
        other_asset_separation="Distinct source assets; unqualified numeric episode IDs are not compared across assets.",
        scope="Previously used fit sources, not fresh evaluation; no claim of pretraining independence or no near duplicates.",
    )


def numerical_source(reader, source):
    ends = reader.all_rows("meta/episode_ends")
    starts = np.r_[0, ends[:-1]]
    start, end = int(starts[source]), int(ends[source])
    if end - start <= DEADLINE:
        raise ValueError(f"Source {source} lacks a real raw50 successor")
    rows = start + np.arange(DEADLINE + 1)
    pose = reader.rows("data/state", rows).astype(np.float32)
    velocity = reader.rows("data/agent_vel", rows).astype(np.float32)
    expected = np.concatenate((pose, velocity), -1)
    absolute = reader.rows("data/action", rows[:-1]).astype(np.float32)
    with np.load(TRAJECTORIES / f"episode_{source:03d}.npz", allow_pickle=False) as stored:
        relative = stored["raw_relative_actions"][:DEADLINE].copy()
        np.testing.assert_array_equal(stored["raw_absolute_actions"][:DEADLINE], absolute)
        reference_rgb = stored["rgb"][:DEADLINE // STRIDE + 1].copy()
    np.testing.assert_allclose(relative, (absolute - pose[:-1, :2]) / np.float32(100),
                               atol=2e-7, rtol=0)
    if relative.shape != (DEADLINE, 2) or not np.isfinite(relative).all() or np.abs(relative).max() > 1:
        raise ValueError(f"Source {source} has invalid audited extension controls")
    seed = int(reader.rows("data/cog_seed", [start])[0])
    cog = reader.rows("data/cog_local_normed", [start])[0].astype(np.float32)
    return expected, absolute, relative, reference_rgb, seed, cog


def replay_prefix(env, initial, goal, absolute, relative, seed, cog, condition, anchor):
    image, state = env.reset(initial, cog_seed=seed, cog_local_normed=cog)
    images, states, flags, targets, applied = [image], [state], [success(goal, state)], [], []
    for raw in range(anchor):
        gain = gains(condition, raw)
        # The unchanged part uses the original absolute source control, exactly
        # matching the archived simulator's prefix reconstruction.
        if np.array_equal(gain, np.ones(2, dtype=np.float32)):
            target = absolute[raw].copy()
            actual = (target - state[:2]) / np.float32(100)
            np.testing.assert_allclose(actual, relative[raw], atol=2e-6, rtol=0)
        else:
            actual = np.clip(relative[raw] * gain, -1, 1).astype(np.float32)
            target = (state[:2] + np.float32(100) * actual).astype(np.float32)
        image, state = env.step(target)
        images.append(image); states.append(state); flags.append(success(goal, state))
        targets.append(target); applied.append(actual)
    return (np.stack(images), np.stack(states), np.asarray(flags, dtype=bool),
            np.asarray(targets, dtype=np.float32).reshape(-1, 2),
            np.asarray(applied, dtype=np.float32).reshape(-1, 2))


def collect_menu(env, state_vector, absolute, relative, seed, cog, condition, anchor,
                 candidates, fingerprint):
    initial, goal = state_vector[0], state_vector[25]
    prefix = replay_prefix(env, initial, goal, absolute, relative, seed, cog, condition, anchor)
    root_fingerprint = fingerprint(env)
    rgb, states, flags, targets, applied, summaries = [], [], [], [], [], []
    for tape in candidates:
        repeated = replay_prefix(env, initial, goal, absolute, relative, seed, cog, condition, anchor)
        for actual, expected in zip(repeated, prefix, strict=True):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(fingerprint(env), root_fingerprint)
        image, state = repeated[0][-1], repeated[1][-1]
        branch_rgb, branch_states = [image], [state]
        branch_flags, branch_targets, branch_applied = [], [], []
        for offset, command in enumerate(tape):
            actual = np.clip(command * gains(condition, anchor + offset), -1, 1).astype(np.float32)
            target = (state[:2] + np.float32(100) * actual).astype(np.float32)
            image, state = env.step(target)
            branch_rgb.append(image); branch_states.append(state)
            branch_flags.append(success(goal, state)); branch_targets.append(target); branch_applied.append(actual)
        rgb.append(np.stack(branch_rgb)); states.append(np.stack(branch_states))
        flags.append(np.asarray(branch_flags, dtype=bool)); targets.append(np.stack(branch_targets))
        applied.append(np.stack(branch_applied)); summaries.append(outcome(flags[-1], prefix[2]))
    return dict(prefix=prefix, root_fingerprint=root_fingerprint, rgb=np.stack(rgb), states=np.stack(states),
                success=np.stack(flags), absolute=np.stack(targets), applied=np.stack(applied),
                outcomes=summaries)


def collect(output, source_limit):
    for name, value in (("SDL_VIDEODRIVER", "dummy"), ("SDL_AUDIODRIVER", "dummy"),
                        ("PYGAME_HIDE_SUPPORT_PROMPT", "1"), ("QT_QPA_PLATFORM", "offscreen")):
        os.environ.setdefault(name, value)
    sys.path[:0] = [str(SOURCE), str(SOURCE / "public_assets/python_packages")]
    from official_second_plan_data import _TarArrays, _fingerprint, official_env_factory

    selected, old_protocol, separation = source_selection(source_limit)
    anchors = old_protocol["root_raw_offsets"]
    if anchors != [0, 10, 20]:
        raise ValueError("Expected the archived three-root candidate protocol")
    old_manifest = json.loads((MENUS / "manifest.json").read_text(encoding="utf-8"))
    menu_paths = {(entry["episode"], entry["root"]): entry for entry in old_manifest["roots"]}
    with np.load(TRAJECTORIES / "task_goal.npz", allow_pickle=False) as data:
        mean, std = data["action_mean"].astype(np.float32), data["action_std"].astype(np.float32)
    output.mkdir(parents=True, exist_ok=False)
    (output / "public").mkdir(); (output / "audit").mkdir()
    started = time.perf_counter()
    protocol = dict(
        status="STARTED", launched_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
        python=sys.executable, source_selection=separation,
        anchors_raw=anchors, deadline_raw=DEADLINE, conditions=list(CONDITIONS), candidates=CANDIDATES,
        branch_count=len(selected) * len(anchors) * len(CONDITIONS) * CANDIDATES,
        conditions_definition={"nominal": "(1,1) throughout",
                               "persistent_08": "(1,1) raw0..9, then (0.8,0.8) raw10..49",
                               "axis_switch_30": "(1,1) raw0..9, (0.8,1) raw10..29, (1,0.8) raw30..49"},
        candidate_rule="Keep every archived 25-control candidate unchanged, append that source's audited nominal raw-relative controls until global raw50; no selection by outcomes.",
        goal_rule="Keep existing fit menu's predeclared raw25 source pose and goal RGB; it is a historical hindsight local task, not a new claim about the release's full original activity.",
        actual_execution="Clip(command * execution_gain, -1,1); absolute target is actual current cursor + 100 * applied relative command.",
        observation_rule="Dense actual RGB retained, plus native every-five-step RGB; no model or predicted images.",
        model_inputs="Nominal issued controls, actual RGB and predeclared goal. Gains, physical states, CoG and task labels are metadata/supervision, never hidden online inputs.",
        causal_limit="The raw30 switch is hidden until its effects are observed. Pre-switch forecasts must not be trained as if that future switch were known.",
        termination="Execute all controls through raw50 even after success; report prefix success, future first hit, final success and raw-step occupancy separately.",
        training=False,
    )
    write_json(output / "PROTOCOL.json", protocol)
    rows, replayed_prefixes, nominal_checks = [], 0, []
    reader = _TarArrays(SOURCE / "official_pusht_train_shard_00.tar", "shard_00")
    try:
        for source in selected:
            source_started = time.perf_counter()
            expected, absolute, relative, original_rgb, seed, cog = numerical_source(reader, source)
            env = official_env_factory()
            # This numerical continuation verifies the extension independently
            # of every candidate, without ever opening an evaluation trajectory.
            original_images, original_states = env.rollout(expected[0], absolute, seed, cog)
            np.testing.assert_allclose(original_states, expected, atol=1e-3, rtol=0)
            np.testing.assert_array_equal(original_images[::STRIDE], original_rgb)
            nominal_checks.append(dict(source=source, maximum_original_state_error=float(
                np.abs(original_states - expected).max()), raw50_rgb_exact=True))
            for anchor in anchors:
                entry = menu_paths[(source, anchor)]
                with (np.load(MENUS / entry["public"], allow_pickle=False) as public,
                      np.load(MENUS / entry["audit"], allow_pickle=False) as audit):
                    old_tapes = audit["candidate_relative_actions"].copy()
                    old_states = audit["candidate_states"].copy()
                    old_images = public["candidate_rgb"].copy()
                    goal_rgb = public["goal_rgb"].copy()
                    np.testing.assert_array_equal(audit["initial_state"], expected[0])
                    np.testing.assert_array_equal(audit["goal_state"], expected[25])
                    np.testing.assert_array_equal(goal_rgb, original_rgb[5])
                    if old_tapes.shape != (CANDIDATES, 25, 2):
                        raise ValueError("The original candidate count or duration changed")
                extension = np.broadcast_to(relative[anchor + 25:DEADLINE],
                                             (CANDIDATES, DEADLINE - anchor - 25, 2)).copy()
                tapes = np.concatenate((old_tapes, extension), axis=1)
                if not np.isfinite(tapes).all() or np.abs(tapes).max() > 1:
                    raise ValueError("Candidate commands exceed the original relative action domain")
                nominal_prefixes = None
                for condition in CONDITIONS:
                    case_started = time.perf_counter()
                    record = collect_menu(env, expected, absolute, relative, seed, cog,
                                          condition, anchor, tapes, _fingerprint)
                    replayed_prefixes += CANDIDATES
                    if condition == "nominal":
                        np.testing.assert_array_equal(record["states"][:, :26], old_states)
                        np.testing.assert_array_equal(record["rgb"][:, :26:STRIDE], old_images)
                        nominal_prefixes = [np.concatenate((record["prefix"][1][None].repeat(CANDIDATES, 0),
                                                           record["states"][:, 1:]), axis=1)[:, :11].copy(),
                                            np.concatenate((record["prefix"][0][None].repeat(CANDIDATES, 0),
                                                            record["rgb"][:, 1:]), axis=1)[:, :11].copy()]
                    else:
                        for index, values in enumerate((record["states"], record["rgb"])):
                            prefix = record["prefix"][1 if index == 0 else 0]
                            full = np.concatenate((prefix[None].repeat(CANDIDATES, 0), values[:, 1:]), axis=1)
                            np.testing.assert_array_equal(full[:, :11], nominal_prefixes[index])
                    name = f"ep{source:03d}_root{anchor:02d}_{condition}.npz"
                    flags = record["success"]
                    first = np.asarray([item["first_success_offset"] for item in record["outcomes"]], dtype=np.int16)
                    with (output / "public" / name).open("xb") as stream:
                        np.savez_compressed(
                            stream, episode=np.int64(source), root=np.int64(anchor), condition=np.asarray(condition),
                            deadline_raw=np.int64(DEADLINE), prefix_rgb=record["prefix"][0][::STRIDE],
                            prefix_actions=pack(relative[:anchor].reshape(-1, STRIDE, 2), mean, std),
                            goal_rgb=goal_rgb, candidate_actions=pack(tapes.reshape(CANDIDATES, -1, STRIDE, 2), mean, std),
                            candidate_rgb=record["rgb"][:, ::STRIDE], dense_candidate_rgb=record["rgb"],
                            dense_prefix_rgb=record["prefix"][0], candidate_success=flags.any(1),
                            candidate_final_success=flags[:, -1], candidate_first_success_offset=first,
                            candidate_step_success=flags, prefix_hit=np.bool_(record["prefix"][2].any()),
                            candidate_raw_indices=np.arange(anchor, DEADLINE + 1),
                        )
                    with (output / "audit" / name).open("xb") as stream:
                        np.savez_compressed(
                            stream, initial_state=expected[0], goal_state=expected[25], cog_seed=np.int64(seed),
                            cog_local_normed=cog, prefix_states=record["prefix"][1], prefix_success=record["prefix"][2],
                            prefix_absolute_actions=record["prefix"][3], prefix_applied_actions=record["prefix"][4],
                            candidate_states=record["states"], candidate_relative_actions=tapes,
                            candidate_applied_actions=record["applied"], candidate_absolute_actions=record["absolute"],
                            candidate_step_success=flags, root_numerical_state=record["root_fingerprint"],
                        )
                    for candidate in range(CANDIDATES):
                        recalculated = np.asarray([success(expected[25], state)
                                                   for state in record["states"][candidate, 1:]], dtype=bool)
                        np.testing.assert_array_equal(flags[candidate], recalculated)
                        gain_tape = np.stack([gains(condition, raw) for raw in range(anchor, DEADLINE)])
                        np.testing.assert_array_equal(record["applied"][candidate],
                                                      np.clip(tapes[candidate] * gain_tape, -1, 1))
                    item = dict(source=source, anchor_raw=anchor, condition=condition,
                                public=f"public/{name}", audit=f"audit/{name}",
                                actual_future_raw_steps=DEADLINE - anchor, complete_candidates=CANDIDATES,
                                success_count=int(flags.any(1).sum()), final_count=int(flags[:, -1].sum()),
                                prefix_hit=bool(record["prefix"][2].any()), outcomes=record["outcomes"],
                                seconds=time.perf_counter() - case_started,
                                public_bytes=(output / "public" / name).stat().st_size)
                    rows.append(item)
                    with (output / "COLLECTION.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(item, allow_nan=False) + "\n")
                    print(json.dumps(item, allow_nan=False), flush=True)
                    write_json(output / "PROGRESS.json", dict(completed_menus=len(rows),
                        completed_branches=CANDIDATES * len(rows), seconds=time.perf_counter() - started))
                del nominal_prefixes, record
            print(json.dumps(dict(source_complete=source, seconds=time.perf_counter() - source_started)), flush=True)
    except Exception:
        write_json(output / "FAILED.json", dict(traceback=traceback.format_exc(), completed_menus=len(rows),
                                                seconds=time.perf_counter() - started))
        raise
    finally:
        reader.close()
    expected_count = len(selected) * len(anchors) * len(CONDITIONS)
    if len(rows) != expected_count:
        raise AssertionError("The bounded predeclared collection is incomplete")
    coverage = {}
    for condition in CONDITIONS:
        subset = [row for row in rows if row["condition"] == condition]
        coverage[condition] = dict(menus=len(subset), branches=CANDIDATES * len(subset),
                                  successes=sum(row["success_count"] for row in subset),
                                  final_successes=sum(row["final_count"] for row in subset),
                                  mixed_menus=sum(0 < row["success_count"] < CANDIDATES for row in subset),
                                  mixed_unsettled_menus=sum(not row["prefix_hit"] and 0 < row["success_count"] < CANDIDATES
                                                           for row in subset),
                                  already_successful_prefixes=sum(row["prefix_hit"] for row in subset))
    summary = dict(status="COMPLETED", sources=selected, physical_sources=len(selected),
                   menus=len(rows), branches=CANDIDATES * len(rows), deadline_raw=DEADLINE,
                   elapsed_seconds=time.perf_counter() - started, replayed_prefixes=replayed_prefixes,
                   nominal_source_checks=nominal_checks, coverage=coverage, roots=rows,
                   source_selection=separation, training=False)
    write_json(output / "manifest.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key not in ("roots", "source_selection")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-limit", type=int, default=4,
                        help="First N eligible original fit sources, selected before observing any outcome")
    args = parser.parse_args()
    collect(args.output, args.source_limit)


if __name__ == "__main__":
    main()
