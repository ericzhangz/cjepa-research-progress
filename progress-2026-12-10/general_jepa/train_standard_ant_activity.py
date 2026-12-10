"""One frozen matched learning pass over real standard-task native branch trees.

The collector supplies exact candidate probes and real commit/replan outcomes.
No recorded future is an online input: candidate targets and terminal outcomes
enter only the offline losses and the explicitly labelled consumer audit.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.train_ant_activity_tree import (
    ACTIVITY_GRADIENT_MODES, CLIP_NORM, GROUNDING_WEIGHT, LEARNING_RATE, SEED, TEMPERATURE,
    _decision_record, _device_tree, _finite_tensor, _number,
    fixed_menu_regret, gradient_diagnostics, native_planner_cost, objective,
)
from general_jepa.train_native_revision import load_host


SCHEMA = "ant_standard_closedloop_tree_v1"
CREDIT_PREFIX_BLOCKS = 4
CONDITIONS = (("incremental_task", "incremental", 1.0, "early"),
              ("incremental_physical", "incremental", 0.0, "early"),
              ("recurrent_task", "recurrent", 1.0, "early"),
              ("incremental_task_late", "incremental", 1.0, "late"))
COHORTS = {
    "primary_230": (230, tuple(range(8)), tuple(range(8, 12)), 6),
    "reserve_130": (130, tuple(range(12, 26)), tuple(range(26, 32)), 11),
    "ant_author230": (230, (0, 1, 2, 3), (4, 5, 6, 7), 6),
    "fourroom_native130": (130, (0, 1, 3, 7, 8, 11), (25, 29, 30, 34), (9, 8)),
    "fourroom_event50": (None, (0, 1, 3, 7, 8, 11), (25, 29, 30, 34), None),
}
COHORT_PLANNER_BUDGETS = {"primary_230": "local_16x5", "reserve_130": "local_16x5",
                          "ant_author230": "author_default",
                          "fourroom_native130": "fourroom_author_default",
                          "fourroom_event50": "fourroom_author_default"}
COHORT_TASKS = {"primary_230": "ant", "reserve_130": "ant", "ant_author230": "ant",
                "fourroom_native130": "fourroom", "fourroom_event50": "fourroom"}
DOMAIN_SPECS = {
    "ant": dict(sensor_dim=384, visual_dim=256, action_dim=40, deadline_raw=350),
    "fourroom": dict(sensor_dim=192, visual_dim=192, action_dim=10, deadline_raw=210),
}


def domain_spec(protocol):
    task = protocol.get("task", "ant")
    if task not in DOMAIN_SPECS:
        raise ValueError("Expected the frozen AntMaze or FourRoom native domain")
    return task, DOMAIN_SPECS[task]


def published_horizon_map(raw_times, deadline):
    """Call the author's clock module without importing its dataset package."""
    path = (Path(__file__).resolve().parents[1] / "runs/prbd_lewm_tension_20261130/benchmark_runtime/H-JEPA"
            / "stable_worldmodel/solver/solver.py")
    specification = importlib.util.spec_from_file_location("cjepa_published_planning_clock", path)
    clock = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(clock)
    return {str(raw): clock.get_planning_horizon(configured_horizon=23, replanning_interval=10,
                                                steps_taken=raw, eval_budget=deadline)
            for raw in sorted(raw_times)}


def validate_planner_budget(protocol):
    """Name the recorded planner budget without upgrading historical packets."""
    from general_jepa.ant_standard_activity_data import planner_config

    planner = protocol.get("planner")
    if not isinstance(planner, dict):
        raise ValueError("A standard packet must state its executed planner configuration")
    pair = (planner.get("num_samples"), planner.get("n_steps"))
    budgets = {(16, 5): "local_16x5", (100, 90): "author_default", (200, 90): "fourroom_author_default"}
    if pair not in budgets or any(type(value) is not int for value in pair):
        raise ValueError("Expected a frozen local16x5, Ant author100x90 or FourRoom author200x90 planner budget")
    budget = budgets[pair]
    canonical = planner_config(budget)
    required = {name: canonical[name] for name in
                ("optimizer", "lr", "var_scale", "action_noise", "seed", "native_history")}
    if budget != "local_16x5":
        required.update({name: value for name, value in canonical.items() if name != "device"})
    else:
        # Historical16x5 packets did not state layout/stopping metadata. New
        # recorded fields must agree with the unchanged named local dispatch.
        required.update({name: value for name, value in canonical.items() if name != "device" and name in planner})
    for name, value in required.items():
        if planner.get(name) != value:
            raise ValueError(f"Recorded {budget} planner must retain {name}={value}")
    if protocol.get("planner_budget", budget) != budget:
        raise ValueError("The declared planner budget contradicts its executed samples/iterations")
    return budget


def resolve_cohort(protocol):
    """Resolve the frozen source/query signature together with its actual budget."""
    budget = validate_planner_budget(protocol)
    task, _ = domain_spec(protocol)
    signature = (protocol["query_raw"], tuple(protocol["fit_sources"]), tuple(protocol["dev_sources"]))
    cohort = next((name for name, value in COHORTS.items()
                   if value[:3] == signature and COHORT_PLANNER_BUDGETS[name] == budget
                   and COHORT_TASKS[name] == task), None)
    if cohort is None:
        raise ValueError("The source/query/planner signature is not a predeclared standard cohort")
    if protocol.get("cohort", cohort) != cohort:
        raise ValueError("The named cohort contradicts the recorded source/query/planner signature")
    return cohort


def _leaf_costs(node):
    if "terminal_cost" in node:
        return [float(node["terminal_cost"])]
    return [cost for child in node["children"] for cost in _leaf_costs(child)]


def validate_standard_row(row, protocol):
    """Check actual clocks and separately observed frozen-candidate probes."""
    if row["split"] not in {"fit", "dev"} or not isinstance(row["source"], int):
        raise ValueError("Every normal-task root needs an integer source and its frozen split")
    query = (protocol["query_by_source"].get(str(row["source"])) if protocol["query_raw"] is None
             else protocol["query_raw"])
    if type(query) is not int:
        raise ValueError("Only a source with an actual declared query may supply a training tree")
    stride, commit = protocol["stride"], protocol["commit_raw"]
    _, spec = domain_spec(protocol)
    blocks, width, action_width = query // stride, spec["sensor_dim"], spec["action_dim"]
    _finite_tensor(row["goal"], (width,), "normal-task fused goal")
    _finite_tensor(row["history_latents"], (blocks + 1, width), "complete actual causal prefix")
    _finite_tensor(row["history_actions"], (blocks, action_width), "complete actually executed prefix actions")
    if row.get("hindsight_goal", False) or row.get("goal_id", row["source"]) != row["source"]:
        raise ValueError("A standard root must keep its own original task goal")
    if (row.get("query_raw", query) != query or row.get("prefix_hit", False)
            or protocol["query_raw"] is None and row.get("query_raw") != query):
        raise ValueError("Only unsolved predeclared query roots branch; solved full paths remain in collection")
    counts = dict(decision_nodes=0, leaves=0, candidate_blocks=0, candidate_target_blocks=0,
                  prefix_receipts=blocks, edge_receipts=0)

    def visit(node, depth):
        raw = query + commit * depth
        if node.get("raw_time", raw) != raw:
            raise ValueError("Decision/receipt clocks must follow the actual ten-control commits")
        if depth:
            _finite_tensor(node["edge_actions"], (commit // stride, action_width), "actual committed controls")
            _finite_tensor(node["edge_observations"], (commit // stride, width), "actual arrived facts")
            counts["edge_receipts"] += commit // stride
        if "terminal_cost" in node:
            no_alternative = (protocol.get("cohort") == "fourroom_event50"
                              and node.get("branch_reason") == "native_bank_has_no_second_distinct_commit")
            if (depth not in (1, 2) and not (depth == 0 and no_alternative)
                    or float(node["terminal_cost"]) not in (0., 1.)):
                raise ValueError("Real standard leaves must carry binary deadline failure labels")
            remaining = (protocol["deadline_raw"] - raw) // stride
            _finite_tensor(node["continuation_actions"], (remaining, action_width), "actual closed-loop continuation")
            _finite_tensor(node["continuation_observations"], (remaining, width), "actual continuation facts")
            if node.get("continuation_raw_start", raw) != raw:
                raise ValueError("The leaf continuation must start after its actual committed edge")
            if depth == 1 and float(node["terminal_cost"]) != 0 and not no_alternative:
                raise ValueError("Early leaves represent already settled successes only")
            counts["leaves"] += 1
            return
        if depth >= protocol["decisions"]:
            raise ValueError("The recorded decision tree exceeds the frozen two-decision budget")
        horizon = int(protocol["actual_horizon_by_raw"][str(raw)])
        _finite_tensor(node["candidate_actions"], (2, horizon, action_width), "native finite menu")
        _finite_tensor(node["candidate_actual"], (2, horizon, width), "exact snapshot candidate probes")
        observed = node["candidate_observed"]
        if (not isinstance(observed, torch.Tensor) or observed.shape != (2, horizon)
                or observed.dtype != torch.bool or not bool(observed.all())):
            raise ValueError("Every full candidate probe must really execute its declared complete action sequence")
        if not isinstance(node["children"], list) or len(node["children"]) != 2:
            raise ValueError("Every declared menu option needs its own actual commit/replan child")
        _finite_tensor(node["candidate_nominal_scores"], (2,), "released native planner costs")
        for index, child in enumerate(node["children"]):
            torch.testing.assert_close(child["edge_actions"], node["candidate_actions"][index, :2], rtol=0, atol=0)
            torch.testing.assert_close(child["edge_observations"], node["candidate_actual"][index, :2], rtol=0, atol=0)
            visit(child, depth + 1)
        counts["decision_nodes"] += 1
        counts["candidate_blocks"] += 2 * horizon
        counts["candidate_target_blocks"] += int(observed.sum())

    visit(row["root"], 0)
    costs = _leaf_costs(row["root"])
    return dict(counts, source=row["source"], split=row["split"], leaf_costs=costs,
                has_choice_contrast=min(costs) != max(costs))


def load_standard_archive(path):
    archive = torch.load(path, map_location="cpu", weights_only=True)
    if archive.get("schema") != SCHEMA:
        raise ValueError("Expected fresh real standard-task closed-loop trees")
    protocol = archive["protocol"]
    task, spec = domain_spec(protocol)
    if archive.get("task", task) != task:
        raise ValueError("Packet and protocol must identify the same native domain")
    expected = dict(deadline_raw=spec["deadline_raw"], stride=5, commit_raw=10,
                    horizon=23, decisions=2, menu_size=2, cost_last_n=2)
    for name, value in expected.items():
        if protocol.get(name) != value:
            raise ValueError(f"The frozen standard collection must pin {name}={value}")
    cohort = resolve_cohort(protocol)
    query, _, _, horizon = COHORTS[cohort]
    if cohort == "fourroom_event50":
        if protocol.get("candidate_pool_max") != 50:
            raise ValueError("Event recovery requires its frozen native-ranked maximum50 commitment pool")
        sources = protocol["fit_sources"] + protocol["dev_sources"]
        events = protocol.get("original_rank0_first_hit_raw_by_source", {})
        queries = protocol.get("query_by_source", {})
        if set(events) != {str(source) for source in sources} or set(queries) != set(events):
            raise ValueError("Event recovery must freeze every original source event and query before branch outcomes")
        expected_queries = {}
        for source, hit in events.items():
            if hit is not None and (type(hit) is not int or not 1 <= hit <= spec["deadline_raw"]):
                raise ValueError("Original native first hits must be real raw times or an explicit failure")
            event = spec["deadline_raw"] + 1 if hit is None else hit
            time = min(180, 10 * ((event - 1) // 10))
            expected_queries[source] = time if time >= 140 else None
        if (queries != expected_queries or any(time is not None and type(time) is not int for time in queries.values())
                or protocol.get("decision_raw_by_source") != {
                    source: [] if time is None else [time, time + 10] for source, time in expected_queries.items()}):
            raise ValueError("Recovery queries must follow the frozen native-event rule and140..180 bounds")
        raw_times = {raw for time in expected_queries.values() if time is not None for raw in (time, time + 10)}
        expected_horizons = published_horizon_map(raw_times, spec["deadline_raw"])
    else:
        horizons = (horizon, horizon) if isinstance(horizon, int) else horizon
        expected_horizons = dict(zip((str(query), str(query + 10)), horizons, strict=True))
    if protocol["actual_horizon_by_raw"] != expected_horizons:
        raise ValueError("Native planning must retain the released global clock at both real decision times")
    for name in ("sensor_dim", "visual_dim", "action_dim"):
        if name in protocol and protocol[name] != spec[name]:
            raise ValueError(f"The {task} native interface must retain {name}={spec[name]}")
    if task == "fourroom":
        if protocol.get("latent_dim") != spec["sensor_dim"] or protocol.get("action_dim") != spec["action_dim"]:
            raise ValueError("FourRoom must retain its native192D latent and packed10D action interfaces")
    if COHORT_PLANNER_BUDGETS[cohort] != "local_16x5":
        sources = protocol["fit_sources"] + protocol["dev_sources"]
        expected_seeds = {str(source): 42 + source for source in sources}
        if protocol.get("solver_seed_by_task") != expected_seeds or protocol.get("env_reset_seed", 0) is not None:
            raise ValueError("Author native activities must retain official per-task solver seeds and unseeded environment reset")
    if protocol.get("hindsight_goal", False):
        raise ValueError("This learning stage requires the task's original given goal")
    rows = archive["fit"] + archive["dev"]
    if len({row["source"] for row in rows}) != len(rows):
        raise ValueError("Use at most one predeclared chronological query root per source")
    for split in ("fit", "dev"):
        declared = set(protocol[f"{split}_sources"])
        if any(row["split"] != split or row["source"] not in declared for row in archive[split]):
            raise ValueError("Recorded roots must retain their predeclared source roles")
    if set(protocol["fit_sources"]) & set(protocol["dev_sources"]):
        raise ValueError("Fit and development tasks must be source-disjoint")
    coverage = [validate_standard_row(row, protocol) for row in rows]
    return dict(archive, rows=rows, cohort=cohort, planner_budget=COHORT_PLANNER_BUDGETS[cohort],
                task=task, domain_spec=spec), coverage


def oracle_audit(archive, coverage):
    """Report native consumer alignment without filtering formal task credit.

    For uncertain descendants a child represents a cost interval. Disjoint
    ordered intervals determine the sign for every full-support child policy;
    overlapping intervals do not supply a label for the parent's paired score.
    The conflict flag is consumed only by the explicitly named diagnostic.
    """
    records = []
    aligned_sources = set()

    def policy_cost(node, field=None, fixed_rank=None):
        if "terminal_cost" in node:
            return float(node["terminal_cost"])
        index = fixed_rank if fixed_rank is not None else int(node[field].argmin())
        return policy_cost(node["children"][index], field, fixed_rank)

    for row in archive["rows"]:
        nodes = []

        def visit(node, label):
            if "terminal_cost" in node:
                return
            actual = node["candidate_actual"][None]
            scores = native_planner_cost(actual, row["goal"][None])[0]
            node["candidate_true_scores"] = scores
            costs = [_leaf_costs(child) for child in node["children"]]
            bounds = [(min(value), max(value)) for value in costs]
            better = None
            if bounds[0][1] <= bounds[1][0] and bounds[0][0] < bounds[1][1]:
                better = 0
            elif bounds[1][1] <= bounds[0][0] and bounds[1][0] < bounds[0][1]:
                better = 1
            order = None if scores[0] == scores[1] else int(scores.argmin())
            nominal = node["candidate_nominal_scores"]
            nominal_order = None if nominal[0] == nominal[1] else int(nominal.argmin())
            status = ("flat_or_overlapping_outcomes" if better is None else
                      "oracle_tie" if order is None else "aligned" if order == better else "conflict")
            node["oracle_conflict"] = status == "conflict"
            if status == "aligned" and row["split"] == "fit":
                aligned_sources.add(row["source"])
            record = dict(node=label, raw_time=node.get("raw_time"), outcome_bounds=bounds,
                          candidate_nominal_scores=node["candidate_nominal_scores"].tolist(),
                          candidate_true_scores=scores.tolist(), true_better=better,
                          oracle_preferred=order, status=status,
                          nominal_preferred=nominal_order,
                          nominal_true_rank_inversion=(order is not None and nominal_order is not None
                                                       and order != nominal_order),
                          nominal_regret_in_true_native_cost=float(scores[int(nominal.argmin())] - scores.min()),
                          default_activity_score_gradient=True,
                          diagnostic_activity_score_gradient=not node["oracle_conflict"])
            actual_costs = row["goal"].new_tensor([policy_cost(child, "candidate_nominal_scores")
                                                   for child in node["children"]])
            node["fixed_native_child_costs"] = actual_costs
            record["fixed_native_continuation_regret"] = fixed_menu_regret(nominal, scores, actual_costs)
            if "candidate_full_success" in node:
                record["candidate_full_success"] = node["candidate_full_success"].tolist()
            nodes.append(record)
            for index, child in enumerate(node["children"]):
                visit(child, f"{label}/{index}")

        visit(row["root"], "root")
        leaves = _leaf_costs(row["root"])
        native_cost = policy_cost(row["root"], "candidate_nominal_scores")
        records.append(dict(source=row["source"], split=row["split"], nodes=nodes,
                            native_hard_policy_actual_cost=native_cost,
                            observed_horizon_oracle_policy_actual_cost=policy_cost(row["root"], "candidate_true_scores"),
                            fixed_rank_costs=[policy_cost(row["root"], fixed_rank=index) for index in range(2)],
                            best_recorded_leaf_cost=min(leaves), worst_recorded_leaf_cost=max(leaves),
                            native_baseline_mistake_with_recorded_room=bool(native_cost > min(leaves))))
    fit_mixed = list(dict.fromkeys(row["source"] for row in coverage
                                   if row["split"] == "fit" and row["has_choice_contrast"]))
    dev_mixed = list(dict.fromkeys(row["source"] for row in coverage
                                   if row["split"] == "dev" and row["has_choice_contrast"]))
    reasons = []
    if len(fit_mixed) < 2:
        reasons.append("Fewer than two independent fitting sources contain a real recorded choice contrast")
    if not dev_mixed:
        reasons.append("No held-out source has a real recorded choice contrast")
    return dict(rule="Formal/default training retains every activity-score gradient regardless of native consumer agreement. Feasibility requires independent genuinely mixed fitting sources and mixed held-out coverage. Oracle conflicts are reporting labels and optional diagnostic_withhold_conflicts only.",
                actual_child_continuation_definition="Take the current candidate, then the frozen recorded native hard policy at later recorded decisions and the actual closed-loop leaf continuation.",
                regret_definition="p=argmin predicted native cost; t=argmin exact-probe native cost; signed prediction-induced actual regret=Q[p]-Q[t]; nonnegative scoring regret=Q[t]-min(Q); the sum is fixed-menu actual regret.",
                beyond_menu_global_optimum="unidentifiable",
                fit_mixed_sources=fit_mixed, dev_mixed_sources=dev_mixed,
                aligned_mixed_fit_sources=sorted(aligned_sources), task_learning_allowed=not reasons,
                gate_reasons=reasons, rows=records,
                node_counts={status: sum(node["status"] == status for row in records for node in row["nodes"])
                             for status in ("aligned", "conflict", "oracle_tie", "flat_or_overlapping_outcomes")},
                nominal_true_rank_inversions=sum(node["nominal_true_rank_inversion"]
                                                 for row in records for node in row["nodes"]),
                native_baseline_mistakes_with_recorded_room=sum(row["native_baseline_mistake_with_recorded_room"]
                                                               for row in records),
                limitations=["Exact frozen-candidate probes and closed-loop replan outcomes are distinct physical interventions.",
                             "This audit tests the fixed native consumer; it does not replace held-out closed-loop activity evaluation.",
                             "Fixed candidate rank is a baseline diagnostic and never an exclusion criterion."])


@torch.no_grad()
def evaluate(model, rows, device, activity_weight, goal_timing, activity_gradient_mode="full"):
    model.eval()
    results = []
    for original in rows:
        row = _device_tree(original, device)
        loss, activity, grounding, details = objective(
            model, row, activity_weight=activity_weight, credit_prefix_blocks=CREDIT_PREFIX_BLOCKS,
            goal_timing=goal_timing, activity_gradient_mode=activity_gradient_mode)
        if not bool(loss.isfinite()):
            raise FloatingPointError("Nonfinite held-out standard objective")
        results.append(dict(source=row["source"], loss=_number(loss), activity=_number(activity),
                            grounding=_number(grounding), **_decision_record(details)))
    return results


def train_condition(archive, condition, mechanism, activity_weight, goal_timing, device, output,
                    activity_gradient_mode="full", on_optimizer_update=None):
    from general_jepa.stateful_jepa import HiddenContinuationJEPA

    print(json.dumps(dict(condition=condition, task=archive["task"], phase="loading_host", seed=SEED,
                          goal_timing=goal_timing)), flush=True)
    torch.manual_seed(SEED)
    host = load_training_host(archive["task"], device)
    spec = archive["domain_spec"]
    model = HiddenContinuationJEPA(host, visual_dim=spec["visual_dim"], memory_tokens=2, lora_rank=4, mechanism=mechanism)
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    optimizer = torch.optim.AdamW(parameters.values(), lr=LEARNING_RATE)
    records = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with sdpa_kernel(SDPBackend.MATH):
        for step, original in enumerate(archive["fit"], 1):
            row = _device_tree(original, device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            step_started = time.perf_counter()
            print(json.dumps(dict(condition=condition, phase="fit_tree", source=row["source"], step=step)), flush=True)
            loss, activity, grounding, details = objective(
                model, row, activity_weight=activity_weight, credit_prefix_blocks=CREDIT_PREFIX_BLOCKS,
                checkpoint_forecast=True, checkpoint_receipts=True, goal_timing=goal_timing,
                activity_gradient_mode=activity_gradient_mode)
            if not bool(loss.isfinite()):
                raise FloatingPointError(f"Nonfinite {condition} loss on source {row['source']}")
            diagnostics = (gradient_diagnostics(activity, details) if activity_weight and activity.requires_grad
                           else dict(note="No active task derivative in this condition/root"))
            loss.backward()
            invalid = [name for name, value in parameters.items()
                       if value.grad is None or not bool(value.grad.isfinite().all())]
            if invalid:
                raise FloatingPointError(f"Missing/nonfinite parameter gradients: {invalid}")
            norm = float(torch.nn.utils.clip_grad_norm_(list(parameters.values()), CLIP_NORM, error_if_nonfinite=True))
            optimizer.step()
            if on_optimizer_update is not None:
                on_optimizer_update(step)
            if any(not bool(value.isfinite().all()) for value in parameters.values()):
                raise FloatingPointError("The optimizer produced nonfinite parameters")
            record = dict(step=step, source=row["source"], loss=_number(loss), activity=_number(activity),
                          grounding=_number(grounding), gradient_preclip_l2=norm, clip_applied=norm > CLIP_NORM,
                          gradient=diagnostics, detached_prefix_blocks=details["detached_prefix_blocks"],
                          attached_prefix_blocks=details["attached_prefix_blocks"], counts=details["counts"],
                          physical_target_blocks=details["physical_target_blocks"], hidden_shape=details["hidden_shape"],
                          seconds=time.perf_counter() - step_started, **_decision_record(details))
            records.append(record)
            with (output / "TRAIN.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(condition=condition, **record), allow_nan=False) + "\n")
            print(json.dumps(dict(condition=condition, **record), allow_nan=False), flush=True)
        checkpoint = output / f"{condition}.pt"
        torch.save(dict(schema="ant_standard_activity_checkpoint_v1", condition=condition, mechanism=mechanism,
                        task=archive["task"],
                        goal_timing=goal_timing,
                        planner_budget=archive["planner_budget"],
                        activity_gradient_mode=activity_gradient_mode,
                        seed=SEED, visual_dim=spec["visual_dim"], sensor_dim=spec["sensor_dim"],
                        action_dim=spec["action_dim"], memory_tokens=2, lora_rank=4,
                        parameters={name: value.detach().cpu() for name, value in parameters.items()}), checkpoint)
        # The full predetermined pass is complete before development outcomes
        # are evaluated by a learned model. No checkpoint/model selection runs.
        fit_after = evaluate(model, archive["fit"], device, activity_weight, goal_timing, activity_gradient_mode)
        dev_after = evaluate(model, archive["dev"], device, activity_weight, goal_timing, activity_gradient_mode)
    result = dict(condition=condition, mechanism=mechanism, activity_weight=activity_weight, goal_timing=goal_timing,
                  activity_gradient_mode=activity_gradient_mode,
                  optimizer_steps=len(records), fit_source_order=[row["source"] for row in archive["fit"]],
                  trainable_parameters=sum(value.numel() for value in parameters.values()), fit=records,
                  native_blocks=len(model.native.transformer.layers), memory_tokens=model.memory_tokens,
                  hidden_dim=model.hidden_dim, lora_rank=model.lora_rank,
                  fit_after=fit_after, dev_after=dev_after, checkpoint=str(checkpoint),
                  seconds=time.perf_counter() - started,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    del model, host, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def load_training_host(task, device):
    if task == "ant":
        return load_host("ant", device)
    if task == "fourroom":
        from general_jepa.lewm_rollout import _native_module

        return _native_module("gile_lewm").make_host("fourroom", str(device)).eval().requires_grad_(False)
    raise ValueError("Expected an authorized native AntMaze or FourRoom host")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--activity-gradient-mode", choices=ACTIVITY_GRADIENT_MODES, default="full")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    archive, coverage = load_standard_archive(args.data)
    audit = oracle_audit(archive, coverage)
    collection_path = args.data.parent / "COLLECTION.json"
    collection = json.loads(collection_path.read_text(encoding="utf-8")) if collection_path.exists() else {}
    declared = set(archive["protocol"]["fit_sources"] + archive["protocol"]["dev_sources"])
    summaries = collection.get("by_source", [])
    accounted = {row["source"] for row in summaries}
    declared_dev = set(archive["protocol"]["dev_sources"])
    recorded_dev = declared_dev & accounted
    dev_task_coverage_status = ("unrun" if not recorded_dev else
                                "complete" if recorded_dev == declared_dev else "partial")
    tree_sources = {row["source"] for row in summaries if row.get("tree_collected", False)}
    archived_sources = {row["source"] for row in archive["rows"]}
    def retained_without_tree(summary):
        if archive["cohort"] == "fourroom_event50":
            source = str(summary["source"])
            return (archive["protocol"]["query_by_source"][source] is None
                    and summary.get("branch_reason") == "native_activity_already_settled_before_later_window"
                    and summary.get("leaf_costs") == [0.])
        return summary.get("prefix_hit", False) and summary.get("leaf_costs") == [0.]

    settled_sources_valid = all(retained_without_tree(row) for row in summaries if not row.get("tree_collected", False))
    collection_complete = (collection.get("status") == "complete" and accounted == declared
                           and len(summaries) == len(declared) and tree_sources == archived_sources
                           and settled_sources_valid)
    if not collection_complete:
        audit["task_learning_allowed"] = False
        audit["gate_reasons"].append("The full predeclared cohort has not completed its auditable collection")
    args.output.mkdir(parents=True)
    report = dict(schema="ant_standard_activity_training_v1", data=str(args.data), command=sys.argv,
                  cohort=archive["cohort"],
                  task=archive["task"], domain_spec=archive["domain_spec"],
                  planner_budget=archive["planner_budget"],
                  activity_gradient_mode=args.activity_gradient_mode,
                  device=args.device, python_executable=sys.executable, python_version=sys.version,
                  torch_version=str(torch.__version__),
                  seed=SEED, epochs=1, order="predeclared collection order, one chronological query/source",
                  credit_prefix_blocks=CREDIT_PREFIX_BLOCKS, conditions=list(CONDITIONS),
                  temperature=TEMPERATURE, learning_rate=LEARNING_RATE, grounding_weight=GROUNDING_WEIGHT,
                  clip_norm=CLIP_NORM, protocol=archive["protocol"], coverage=coverage, oracle_audit=audit,
                  collection_complete=collection_complete, collected_source_ids=sorted(accounted),
                  collection_stage_status=collection.get("status", "unrecorded"),
                  dev_task_coverage_status=dev_task_coverage_status,
                  recorded_dev_task_ids=sorted(recorded_dev), unrun_dev_task_ids=sorted(declared_dev - accounted),
                  completed_conditions=[], optimizer_updates=0, training_started=False, status="validated",
                  limitations=["Activity credit reaches the last four factual prefix receipts and real edges feeding later recorded decisions; terminal-edge receipts provide physical grounding only.",
                               "Earlier public receipt states are reconstructed under no_grad; every earlier prediction receives local physical parameter gradients from its detached public state.",
                               "All flat roots are retained and provide physical grounding; they cannot establish task learning.",
                               "Matched calls and capacity here do not establish equivalence to full-history rereading under a response deadline.",
                               "One fixed pass and source-disjoint development trees do not establish formal benchmark gains."])
    if archive["cohort"] == "fourroom_event50":
        report["limitations"].append("Per-source recovery queries were fixed offline from archived native events; they are not an online query policy.")
    write_json(args.output / "PROTOCOL.json", {key: value for key, value in report.items()
                                                if key not in {"coverage", "oracle_audit", "completed_conditions"}})
    write_json(args.output / "ORACLE.json", audit)
    write_json(args.output / "REPORT.json", report)
    if args.validate_only or not audit["task_learning_allowed"]:
        report["status"] = "validation_only" if audit["task_learning_allowed"] else "activity_learning_blocked_by_coverage"
        report["validation_only_requested"] = args.validate_only
        write_json(args.output / "REPORT.json", report)
        print(json.dumps(dict(status=report["status"], reasons=audit["gate_reasons"])), flush=True)
        return
    torch.set_num_threads(2)
    device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75, device)
    started = time.perf_counter()
    for condition, mechanism, weight, timing in CONDITIONS:
        report["status"] = "training_one_frozen_pass"
        report["training_started"] = True
        report["active_condition"] = condition
        report["active_condition_optimizer_updates"] = 0
        completed_updates = report["optimizer_updates"]
        write_json(args.output / "REPORT.json", report)

        def record_optimizer_update(step):
            if step != report["active_condition_optimizer_updates"] + 1:
                raise RuntimeError("Optimizer progress must follow the frozen sequential source order")
            report["active_condition_optimizer_updates"] = step
            report["optimizer_updates"] = completed_updates + step
            write_json(args.output / "REPORT.json", report)

        try:
            result = train_condition(archive, condition, mechanism, weight, timing, device, args.output,
                                     activity_gradient_mode=args.activity_gradient_mode,
                                     on_optimizer_update=record_optimizer_update)
            if report["optimizer_updates"] != completed_updates + result["optimizer_steps"]:
                raise RuntimeError("Training result and persisted optimizer progress disagree")
        except BaseException as error:
            report["status"] = "failed"
            report["failure"] = dict(condition=condition, exception=type(error).__name__, message=str(error))
            report["seconds"] = time.perf_counter() - started
            write_json(args.output / "REPORT.json", report)
            raise
        report["completed_conditions"].append(result)
        report["optimizer_updates"] = sum(row["optimizer_steps"] for row in report["completed_conditions"])
        report["seconds"] = time.perf_counter() - started
        write_json(args.output / "REPORT.json", report)
    report["status"] = "completed_one_frozen_pass"
    report.pop("active_condition")
    report.pop("active_condition_optimizer_updates")
    write_json(args.output / "REPORT.json", report)


if __name__ == "__main__":
    main()
