"""Run native and frozen learned controllers on the same held AntMaze tasks.

Each assigned episode runs raw0..350 with the published planner. The primary
task checkpoint receives paired early/late goal access to factual preparation;
private planning always receives the task goal. Completed episode rows and raw
traces are committed separately so an interrupted matrix can resume.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from general_jepa import ant_standard_activity_data as data
from general_jepa.ant_hidden_policy import AntHiddenPolicy
from general_jepa.train_native_revision import load_host, native_attention


SCHEMA = "ant_standard_activity_checkpoint_v1"


def planner_budget(protocol):
    """Accept the existing small budget or the bound author-default budget."""
    from general_jepa.train_standard_ant_activity import validate_planner_budget

    validate_planner_budget(protocol)
    return {key: protocol["planner"][key] for key in ("num_samples", "n_steps")}


def checkpoint_specs(paths, *, all_timings=False):
    """Use the frozen six-arm matrix; optionally expand all timing pairs."""
    files = []
    for path in paths:
        candidates = sorted(path.glob("*.pt")) if path.is_dir() else [path]
        if not candidates:
            raise FileNotFoundError(f"No checkpoints in {path}")
        files.extend(candidate.resolve() for candidate in candidates)
    if len(set(files)) != len(files):
        raise ValueError("The same checkpoint was supplied more than once")
    specs = [dict(name="native", checkpoint=None, timing=None, mechanism="published")]
    order = {"incremental_task": 0, "incremental_task_late": 1,
             "incremental_physical": 2, "recurrent_task": 3}
    packets = []
    for path in files:
        packet = torch.load(path, map_location="cpu", weights_only=True)
        if packet.get("schema") != SCHEMA:
            raise ValueError(f"Expected {SCHEMA}: {path}")
        condition = packet["condition"]
        if not condition or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in condition):
            raise ValueError("Checkpoint condition must be a simple episode filename component")
        if condition not in order:
            raise ValueError(f"Checkpoint condition is outside the declared comparison matrix: {condition}")
        packets.append((path, packet))
    for path, packet in sorted(packets, key=lambda item: order[item[1]["condition"]]):
        condition = packet["condition"]
        training_timing = packet.get("goal_timing", "early")
        expected_timing = "late" if condition == "incremental_task_late" else "early"
        if training_timing != expected_timing:
            raise ValueError(f"Checkpoint goal timing contradicts its declared condition: {condition}")
        timings = (("early", "late") if all_timings or condition == "incremental_task" else (training_timing,))
        for timing in timings:
            specs.append(dict(name=f"{condition}__{timing}", checkpoint=str(path), timing=timing,
                              mechanism=packet["mechanism"], training_goal_timing=training_timing,
                              training_planner_budget=packet.get("planner_budget", "local_16x5")))
    if len({spec["name"] for spec in specs}) != len(specs):
        raise ValueError("Checkpoint condition names must be unique across the evaluation matrix")
    return specs


def evaluation_sources(specs, tasks=None, protocol_path=None):
    """Resolve exact held IDs from recorded primary/reserve training authority."""
    from general_jepa.train_standard_ant_activity import COHORTS, COHORT_PLANNER_BUDGETS, resolve_cohort

    learned = [spec for spec in specs if spec["checkpoint"] is not None]
    paths = [] if protocol_path is None else [protocol_path.resolve()]
    for spec in learned:
        recorded = Path(spec["checkpoint"]).parent / "PROTOCOL.json"
        if recorded.exists() and recorded not in paths:
            paths.append(recorded)
    protocols, cohorts, budgets = [], [], []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        protocol = payload.get("protocol", payload)
        if protocol.get("schema") != "ant_standard_closedloop_tree_v1":
            raise ValueError(f"Expected a recorded standard collection/training protocol: {path}")
        cohort = resolve_cohort(protocol)
        if payload.get("cohort", cohort) != cohort:
            raise ValueError(f"Recorded source/query signature does not match a frozen cohort: {path}")
        for key, value in dict(deadline_raw=350, stride=5, commit_raw=10, horizon=23, cost_last_n=2).items():
            if protocol.get(key) != value:
                raise ValueError(f"Recorded evaluation authority must retain {key}={value}")
        if protocol.get("source_split", {"fit": protocol["fit_sources"], "dev": protocol["dev_sources"]}) != {
                "fit": protocol["fit_sources"], "dev": protocol["dev_sources"]}:
            raise ValueError("Recorded protocol contains contradictory source splits")
        if "collection_complete" in payload and not payload["collection_complete"]:
            raise ValueError("A training protocol with incomplete collection is not evaluation authority")
        protocols.append(protocol)
        cohorts.append(cohort)
        budgets.append(planner_budget(protocol))
    if learned and not protocols:
        raise ValueError("Learned evaluation requires its recorded training PROTOCOL.json or explicit --protocol")
    if len(set(cohorts)) > 1:
        raise ValueError("Evaluation checkpoints/protocols belong to different source cohorts")
    if budgets and any(budget != budgets[0] for budget in budgets[1:]):
        raise ValueError("Evaluation checkpoints/protocols belong to different planner budgets")
    if protocols:
        cohort, protocol = cohorts[0], protocols[0]
        for spec in learned:
            if spec.get("training_planner_budget", COHORT_PLANNER_BUDGETS[cohort]) != COHORT_PLANNER_BUDGETS[cohort]:
                raise ValueError("Checkpoint training budget differs from its bound protocol")
        sources = list(protocol["dev_sources"]) if tasks is None else tasks
        authority = dict(kind="recorded_protocol", paths=[str(path) for path in paths])
    else:
        if not tasks:
            raise ValueError("Native-only evaluation requires explicit --tasks or a recorded --protocol")
        candidates = [name for name, value in COHORTS.items()
                      if COHORT_PLANNER_BUDGETS[name] == "local_16x5" and set(tasks) <= set(value[2])]
        if len(candidates) != 1:
            raise ValueError("Native-only tasks must lie wholly within held IDs8..11 or26..31")
        cohort = candidates[0]
        protocol = data.protocol("late230" if cohort == "primary_230" else "early130")
        sources = tasks
        authority = dict(kind="explicit_native_only_tasks")
    if not sources or len(set(sources)) != len(sources) or not set(sources) <= set(COHORTS[cohort][2]):
        raise ValueError("Evaluation tasks must be a nonempty unique subset of the recorded held-out IDs")
    return list(sources), cohort, protocol, authority


def load_controller(spec, device):
    """Use a fresh released host so learned LoRA cannot modify the native arm."""
    host = load_host("ant", device)
    if spec["checkpoint"] is None:
        return host, None
    from general_jepa.stateful_jepa import HiddenContinuationJEPA

    packet = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
    if packet.get("schema") != SCHEMA or packet["mechanism"] != spec["mechanism"]:
        raise ValueError("Checkpoint metadata changed since the matrix was declared")
    model = HiddenContinuationJEPA(host, visual_dim=packet["visual_dim"],
                                   memory_tokens=packet["memory_tokens"], lora_rank=packet["lora_rank"],
                                   mechanism=packet["mechanism"]).to(device)
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    saved = packet["parameters"]
    if set(parameters) != set(saved):
        raise ValueError(f"Checkpoint parameter keys differ: missing={set(parameters) - set(saved)}, extra={set(saved) - set(parameters)}")
    with torch.no_grad():
        for name, parameter in parameters.items():
            value = saved[name]
            if value.shape != parameter.shape or not bool(value.isfinite().all()):
                raise ValueError(f"Invalid checkpoint tensor {name}")
            parameter.copy_(value)
    model.eval().requires_grad_(False)
    return host, AntHiddenPolicy(model, timing=spec["timing"])


class PublicRootGuard:
    """Check the existing public state survives every private planner solve."""
    def __init__(self, planner, policy):
        self.planner, self.policy = planner, policy
        self.checked_solves = 0

    def solve(self, *args, **kwargs):
        if self.policy.pending is not None:
            raise RuntimeError("Planning cannot start before the last real fact is committed")
        root = self.policy.public
        hidden, anchor = root.hidden.detach().clone(), root.anchor.detach().clone()
        menu = self.planner.solve(*args, **kwargs)
        if (self.policy.public is not root or self.policy.pending is not None
                or not torch.equal(root.hidden, hidden) or not torch.equal(root.anchor, anchor)):
            raise AssertionError("Private planning wrote back to public activity state")
        self.checked_solves += 1
        return menu


def run_episode(task, source, seed, host, policy, protocol=None):
    """One actual controller; the shared driver enforces issue→execute→submit."""
    wrapper = None
    began = time.perf_counter()
    receipts, issued = [], None
    budget = None if protocol is None else planner_budget(protocol)
    author = budget == dict(num_samples=100, n_steps=90)

    def encode_observation(pixels, proprio):
        options = dict(visual_layout="native_contiguous") if author else {}
        return data.encode(host, pixels, proprio, **options).to(host.device)

    try:
        wrapper, env, goal, setup = data.setup_task(task, seed=seed)
        pixels, body = setup["initial_pixels"], setup["initial_proprio"]
        options = dict(budget="author_default") if author else {}
        planner = data.NativePlanner(host, model=policy, seed=seed, **options)
        active_planner = planner
        if policy is not None:
            with native_attention("ant"):
                anchor = encode_observation(pixels[None], body[None])
                target = encode_observation(goal["pixels"][None], goal["proprio"][None])
            policy.reset(anchor, target)
            active_planner = PublicRootGuard(planner, policy)

        def before_block(raw_start, action):
            nonlocal issued
            if issued is not None:
                raise RuntimeError("A block cannot be issued while another awaits its real observation")
            packed = torch.as_tensor(action, device=host.device, dtype=torch.float32)[None]
            issued_at = time.perf_counter()
            policy.issue(packed)
            issued = dict(raw_start=raw_start, action=packed.detach().cpu(),
                          issue_seconds=time.perf_counter() - issued_at,
                          issued_prediction=policy.pending.prediction.detach().cpu())

        def receipt(raw_end, action, rgb, proprio):
            nonlocal issued
            if issued is None or raw_end != issued["raw_start"] + data.STRIDE:
                raise RuntimeError("A fact must arrive after its issued five-control block")
            packed = torch.as_tensor(action, dtype=torch.float32)[None]
            if not torch.equal(packed, issued["action"]):
                raise AssertionError("Receipt does not belong to the actually issued action")
            observed = encode_observation(rgb[None], proprio[None])
            received_at = time.perf_counter()
            policy.submit(observed)
            if policy.pending is not None or not torch.equal(policy.public.anchor, observed):
                raise AssertionError("The returned real encoding must be committed exactly")
            receipts.append(dict(issued, raw_end=raw_end, submit_seconds=time.perf_counter() - received_at,
                                 observed=observed.detach().cpu(), hidden=policy.public.hidden.detach().cpu()))
            issued = None

        with native_attention("ant"):
            trace = data.closedloop(env, active_planner, goal, 0, pixels, body,
                                    before_block_hook=before_block if policy is not None else None,
                                    receipt_hook=receipt if policy is not None else None)
        if issued is not None or (policy is not None and policy.pending is not None):
            raise RuntimeError("The episode ended with an uncommitted action block")
        if (len(trace["controls"]) != data.DEADLINE or len(trace["xy"]) != data.DEADLINE
                or len(trace["pixels"]) != data.DEADLINE // data.STRIDE):
            raise ValueError("The actual episode did not complete the frozen control/receipt clocks")
        actual_success = np.linalg.norm(trace["xy"] - goal["xy"], axis=-1) <= 1.
        np.testing.assert_array_equal(trace["success"], actual_success)
        if policy is not None and len(receipts) != data.DEADLINE // data.STRIDE:
            raise ValueError("Every actual five-control block must commit one real observation")
        positive = np.flatnonzero(actual_success)
        summary = dict(source=source, seed=seed, success=bool(len(positive)),
                       first_hit_raw=int(positive[0] + 1) if len(positive) else -1,
                       terminal_distance=float(np.linalg.norm(trace["xy"][-1] - goal["xy"])),
                       controls=len(trace["controls"]), actual_receipts=len(trace["pixels"]),
                       hidden_receipts=len(receipts), solves=len(planner.records),
                       private_public_checks=0 if policy is None else active_planner.checked_solves,
                       planner_seconds=sum(record["seconds"] for record in planner.records),
                       issue_seconds=sum(record["issue_seconds"] for record in receipts),
                       submit_seconds=sum(record["submit_seconds"] for record in receipts),
                       seconds=time.perf_counter() - began)
        return summary, dict(setup=setup, goal=goal, trace=trace, receipts=receipts, planner_records=planner.records)
    finally:
        if wrapper is not None:
            if wrapper.env.custom_renderer is not None:
                wrapper.env.custom_renderer.close()
            wrapper.close()


def read_completed(output, spec, source, seed):
    stem = f"{spec['name']}__task{source:03d}"
    row_file, trace_file = output / "episodes" / f"{stem}.json", output / "traces" / f"{stem}.pt"
    if not row_file.exists():
        return None, row_file, trace_file
    row = json.loads(row_file.read_text(encoding="utf-8"))
    if (row["condition"] != spec or row["source"] != source or row["seed"] != seed
            or not trace_file.is_file()):
        raise ValueError(f"Incomplete or different completed episode record {row_file}")
    return row, row_file, trace_file


def save_episode(row_file, trace_file, row, trace):
    # A row is the completion marker; orphaned traces can be safely rerun.
    trace_tmp, row_tmp = trace_file.with_suffix(".pt.tmp"), row_file.with_suffix(".json.tmp")
    torch.save(trace, trace_tmp)
    trace_tmp.replace(trace_file)
    data.write_json(row_tmp, row)
    row_tmp.replace(row_file)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoints", nargs="+", type=Path, default=[])
    parser.add_argument("--protocol", type=Path, help="Recorded training or collection protocol; inferred from checkpoint directories")
    parser.add_argument("--tasks", nargs="+", type=int, help="Subset of the recorded held IDs; required for native-only without --protocol")
    parser.add_argument("--all-timings", action="store_true", help="Also evaluate both inference timings for the control checkpoints")
    parser.add_argument("--seed", type=int, default=data.SEED)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    specs = checkpoint_specs(args.checkpoints, all_timings=args.all_timings)
    sources, cohort, collection_protocol, authority = evaluation_sources(specs, args.tasks, args.protocol)
    budget = planner_budget(collection_protocol)
    if budget == dict(num_samples=100, n_steps=90) and args.seed != collection_protocol["seed"]:
        raise ValueError("Author-default evaluation must retain the bound collection seed")
    frozen = dict(schema="ant_standard_activity_evaluation_v1", task_pack=str(data.TASKS), sources=sources,
                  cohort=cohort, source_authority=authority,
                  planner_budget=budget,
                  seed=args.seed, conditions=specs, device=args.device, collection_protocol=collection_protocol,
                  episode="raw0..350 real replan/commit, no teacher tail or counterfactual truth input",
                  goal_timing="early uses actual goal in factual preparation; late uses current anchor; private planning sees actual goal in both",
                  budget=f"same{budget['num_samples']}sample{budget['n_steps']}iteration bound native optimizer, adaptiveH23, min(2,H) commits, stride5; all receipt work and latency recorded",
                  success="post-control raw1..350 XY<=1m, raw0 excluded; continue to deadline after hit",
                  parameter_policy="frozen weights; paired early/late inference on incremental_task; late-trained late, physical early, recurrent early by default")
    args.output.mkdir(parents=True, exist_ok=True)
    for folder in ("episodes", "traces"):
        (args.output / folder).mkdir(exist_ok=True)
    protocol_file = args.output / "PROTOCOL.json"
    if protocol_file.exists():
        if json.loads(protocol_file.read_text(encoding="utf-8")) != frozen:
            raise ValueError("Existing evaluation matrix differs; use a separate output directory")
    else:
        data.write_json(protocol_file, frozen)
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path[:0] = [str(data.RUNTIME), str(data.CODE / "h_jepa"), str(data.CODE)]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(6 * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
    payload = torch.load(data.TASKS, mmap=True, weights_only=False, map_location="cpu")
    if len(payload["data"]) != 50:
        raise ValueError("Expected the released50-task AntMaze task pack")
    rows = []
    for spec in specs:
        host, policy = None, None
        try:
            for source in sources:
                complete, row_file, trace_file = read_completed(args.output, spec, source, args.seed)
                if complete is not None:
                    rows.append(complete)
                    continue
                if host is None:
                    host, policy = load_controller(spec, device)
                summary, trace = run_episode(payload["data"][source], source, args.seed, host, policy, collection_protocol)
                row = dict(summary, condition=spec, trace_file=str(trace_file.resolve()))
                save_episode(row_file, trace_file, row, trace)
                rows.append(row)
                data.write_json(args.output / "REPORT.json", dict(protocol=frozen, status="running", episodes=rows))
                print(json.dumps(dict(event="episode_complete", **row), allow_nan=False), flush=True)
        finally:
            del host, policy
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    data.write_json(args.output / "REPORT.json", dict(
        protocol=frozen, status="completed", episodes=rows,
        by_condition={spec["name"]: dict(episodes=sum(row["condition"] == spec for row in rows),
                                         successes=sum(row["success"] for row in rows if row["condition"] == spec))
                      for spec in specs}))


if __name__ == "__main__":
    main()
