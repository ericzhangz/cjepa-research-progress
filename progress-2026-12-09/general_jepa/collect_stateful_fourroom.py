"""Collect actual FourRoom continuations under fixed, source-disjoint execution conditions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from runs.prbd_fourroom_preflight_20261202.collect import (
    ASSET, CODE, DEADLINE, ROOTS, STRIDE, advance, array, configuration, fact, image, json_file,
    load_pack, menu, restore_task, rng_record,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "general_jepa/results/stateful_interference_20261209/fourroom"
HISTORICAL = ROOT / "runs/hjepa_official_fourroom_flat_20261115/tasks.csv"
HELDOUT = (25, 29, 30, 34)
CONDITIONS = ("nominal", "gain_0p8", "axis_swap_0p8", "distractor_speed_1p5")


def historical_success():
    with HISTORICAL.open(newline="", encoding="utf-8") as stream:
        results = {int(row["task_index"]): row for row in csv.DictReader(stream)}
    if any(results[task]["success"] != "True" for task in HELDOUT):
        raise ValueError("Historical one-frame baseline does not support the fixed heldout task set")
    return {task: int(results[task]["steps_to_success"]) for task in HELDOUT}


def execution_conditions(condition, query):
    gains = np.ones((DEADLINE, 2), dtype=np.float32)
    onset = query - 2 * STRIDE
    speed = 1.
    if condition == "gain_0p8":
        gains[onset:] = .8
    elif condition == "axis_swap_0p8":
        switch = query - STRIDE
        gains[onset:switch, 0] = .8
        gains[switch:, 1] = .8
    elif condition == "distractor_speed_1p5":
        speed = 1.5
    return gains, onset, speed


def collect_menu(episode, meta, kwargs, task, query, condition):
    # The environment aliases its distractor coordinates. Give each new reset
    # privately copied coordinates so conditions cannot mutate the source pack.
    episode = dict(episode, distractor_xy=array(episode["distractor_xy"])[:1].copy())
    env, seed = restore_task(episode, kwargs, meta)
    gains, onset, speed = execution_conditions(condition, query)
    nominal_prefix = array(episode["action"])[:query].astype(np.float32)
    candidates, candidate_ids = menu(episode, task, query)
    selected = candidate_ids < 8
    candidates, candidate_ids = candidates[selected], candidate_ids[selected]
    effective_prefix = nominal_prefix * gains[:query]
    effective_candidates = candidates * gains[None, query:]
    try:
        initial = fact(env)
        if env.unwrapped._n_active != 1:
            raise ValueError(f"Task {task} does not have the one released active distractor")
        prefix = [(*initial, False)]
        frames = [image(env.render())]
        for tick, action in enumerate(effective_prefix, 1):
            if tick == onset + 1:
                env.unwrapped.distractor_speed *= speed
            prefix.append(advance(env, action))
            if tick % STRIDE == 0:
                frames.append(image(env.render()))
        if condition == "nominal":
            expected_prefix = array(episode["state"])[:query + 1]
            np.testing.assert_allclose(np.asarray([frame[0] for frame in prefix]), expected_prefix,
                                       rtol=0, atol=1e-4)
        root_rng = rng_record(env)
        root_position, root_distractors, _ = fact(env)
        prefix_rgb = np.asarray(frames)
        positions = np.empty((len(candidates), DEADLINE + 1, 2), dtype=np.float32)
        distractors = np.empty((len(candidates), DEADLINE + 1, *root_distractors.shape), dtype=np.float32)
        distances = np.empty((len(candidates), DEADLINE + 1), dtype=np.float64)
        success = np.empty((len(candidates), DEADLINE + 1), dtype=bool)
        future_rgb = np.empty((len(candidates), (DEADLINE - query) // STRIDE, *frames[-1].shape), dtype=np.uint8)
        for index, actions in enumerate(effective_candidates):
            branch = deepcopy(env)
            try:
                restored_position, restored_distractors, _ = fact(branch)
                np.testing.assert_array_equal(restored_position, root_position)
                np.testing.assert_array_equal(restored_distractors, root_distractors)
                np.testing.assert_array_equal(image(branch.render()), frames[-1])
                if rng_record(branch) != root_rng or branch._elapsed_steps != query:
                    raise ValueError("The copied candidate root must preserve both RNGs and the raw clock")
                for tick, (xy, moving, distance, hit) in enumerate(prefix):
                    positions[index, tick], distractors[index, tick] = xy, moving
                    distances[index, tick], success[index, tick] = distance, hit
                for tick, action in enumerate(actions, query + 1):
                    xy, moving, distance, hit = advance(branch, action)
                    positions[index, tick], distractors[index, tick] = xy, moving
                    distances[index, tick], success[index, tick] = distance, hit
                    if tick % STRIDE == 0:
                        future_rgb[index, (tick - query) // STRIDE - 1] = image(branch.render())
            finally:
                branch.close()
        after_query = success[:, query + 1:]
        future_hit = after_query.any(axis=-1)
        first_hit = np.where(future_hit, after_query.argmax(axis=-1) + query + 1, -1)
        public = dict(goal_rgb=image(episode["pixels"][-1]), prefix_rgb=prefix_rgb,
                      prefix_raw=np.arange(0, query + 1, STRIDE), prefix_actions=nominal_prefix,
                      candidate_actions=candidates, candidate_rgb=future_rgb,
                      candidate_rgb_raw=np.arange(query + STRIDE, DEADLINE + 1, STRIDE))
        truth = dict(seed=np.asarray(seed), candidate_ids=candidate_ids, prefix_success=success[0, 1:query + 1].any(),
                     future_success=future_hit, final_success=success[:, -1], first_hit_raw=first_hit,
                     success=success, distances=distances, positions=positions, distractor_positions=distractors,
                     effective_prefix_actions=effective_prefix, effective_candidate_actions=effective_candidates,
                     root_rng=np.asarray(root_rng))
        if np.any(~np.isfinite(positions)) or np.any(~np.isfinite(distances)):
            raise ValueError("The fixed-deadline continuations must all contain real outcomes")
        return public, truth
    finally:
        env.close()


def compare_nominal(reference, public, truth, query, condition):
    base_public, base_truth = reference
    before = query - 2 * STRIDE
    np.testing.assert_array_equal(public["candidate_actions"], base_public["candidate_actions"])
    np.testing.assert_array_equal(public["prefix_actions"], base_public["prefix_actions"])
    np.testing.assert_array_equal(public["goal_rgb"], base_public["goal_rgb"])
    np.testing.assert_array_equal(public["prefix_rgb"][:before // STRIDE + 1],
                                  base_public["prefix_rgb"][:before // STRIDE + 1])
    np.testing.assert_array_equal(truth["positions"][:, :before + 1], base_truth["positions"][:, :before + 1])
    if condition == "distractor_speed_1p5":
        np.testing.assert_array_equal(truth["positions"], base_truth["positions"])
        np.testing.assert_array_equal(truth["success"], base_truth["success"])
    nominal = base_truth["future_success"]
    current = truth["future_success"]
    return dict(lost_vs_nominal=int((nominal & ~current).sum()),
                gained_vs_nominal=int((~nominal & current).sum()),
                query_rgb_changed=bool(np.any(public["prefix_rgb"][-1] != base_public["prefix_rgb"][-1])),
                future_rgb_changed=bool(np.any(public["candidate_rgb"] != base_public["candidate_rgb"])))


def write_npz(path, arrays):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def coverage(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row["condition"]].append(row)
    return [dict(split=split, condition=condition, roots=len(group),
                 distinct_sources=len({row["source"] for row in group}),
                 complete_real_candidates=sum(row["candidates"] for row in group),
                 future_hits=sum(row["future_hits"] for row in group),
                 final_hits=sum(row["final_hits"] for row in group),
                 mixed_unsettled_roots=sum(row["mixed_unsettled"] for row in group),
                 roots_with_any_future_hit=sum(row["future_hits"] > 0 for row in group),
                 lost_vs_nominal=sum(row["lost_vs_nominal"] for row in group),
                 gained_vs_nominal=sum(row["gained_vs_nominal"] for row in group),
                 query_rgb_changed_roots=sum(row["query_rgb_changed"] for row in group),
                 future_rgb_changed_roots=sum(row["future_rgb_changed"] for row in group))
            for (split, condition), group in groups.items()]


def collect(task_pack, output, *, full_panel=False):
    historical = historical_success()
    fit = tuple(range(16 if full_panel else 4))
    roots = ROOTS if full_panel else (50,)
    if set(fit) & set(HELDOUT):
        raise ValueError("Fit and heldout sources must be disjoint")
    payload = load_pack(task_pack)
    if len(payload["data"]) != 50:
        raise ValueError("Heldout 25/29/30/34 require the complete 50-task archive")
    config, kwargs = configuration(CODE)
    output.mkdir(parents=True, exist_ok=False)
    (output / "public").mkdir()
    (output / "truth").mkdir()
    json_file(output / "PROTOCOL.json", dict(
        task="fourroom", source=str(task_pack), environment_config=str(config),
        source_split=dict(fit=list(fit), heldout=list(HELDOUT)), historical_nominal_first_hits=historical,
        roots_raw=list(roots), deadline_raw=DEADLINE, stride_raw=STRIDE, conditions=list(CONDITIONS),
        nominal="Original released moving distractor and unmodified executed controls",
        gain_0p8="Hidden execution gain 0.8 on both axes from query minus ten steps onward",
        axis_swap_0p8="Hidden x gain 0.8 from query minus ten steps, then y gain 0.8 after five steps",
        distractor_speed_1p5="Original controller and RNG with distractor speed ×1.5 after query minus ten steps",
        menu="Eight archived main tapes with rotated first five controls, released suffix until raw75, then zeros",
        timing="Each lookup uses the prefix and goal image from the official task. Future RGB starts at query+5.",
        label="Actual environment terminated flags after query through raw210. Continue to record after first hit.",
        replay="Fresh official task; copied Gym root and RNG within each condition; identical nominal tapes across conditions",
    ))
    began = time.perf_counter()
    rows = []
    for split, tasks in (("fit", fit), ("heldout", HELDOUT)):
        for task in tasks:
            episode, metadata = payload["data"][task], payload["task_info"]["tasks"][task]
            for query in roots:
                reference = None
                for condition in CONDITIONS:
                    public, truth = collect_menu(episode, metadata, kwargs, task, query, condition)
                    if condition == "nominal":
                        reference = public, truth
                    paired = compare_nominal(reference, public, truth, query, condition)
                    name = f"task{task:03d}_raw{query:03d}_{condition}.npz"
                    public_path, truth_path = Path("public") / name, Path("truth") / name
                    write_npz(output / public_path, public)
                    write_npz(output / truth_path, truth)
                    hit = truth["future_success"]
                    row = dict(source=task, split=split, query_raw=query, condition=condition,
                               public=public_path.as_posix(), truth=truth_path.as_posix(),
                               candidates=len(hit), future_hits=int(hit.sum()), final_hits=int(truth["final_success"].sum()),
                               prefix_settled=bool(truth["prefix_success"]),
                               mixed_unsettled=bool(not truth["prefix_success"] and hit.any() and not hit.all()),
                               first_hit_raw=truth["first_hit_raw"].tolist(), **paired)
                    rows.append(row)
                    print(json.dumps(row, allow_nan=False), flush=True)
    report = dict(status="COMPLETED", seconds=time.perf_counter()-began, rows=rows, coverage=coverage(rows))
    json_file(output / "MANIFEST.json", report)
    print(json.dumps(report["coverage"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-pack", type=Path, default=ASSET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--full-panel", action="store_true", help="Use all archived fit tasks and both query times")
    args = parser.parse_args()
    sys.path[:0] = [str(CODE / "h_jepa"), str(CODE)]
    torch.set_num_threads(2)
    collect(args.task_pack, args.output, full_panel=args.full_panel)


if __name__ == "__main__":
    main()
