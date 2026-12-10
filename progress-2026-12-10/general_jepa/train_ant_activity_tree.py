"""Fit native hidden continuation on a complete, real two-decision Ant tree.

Each node scores its complete recorded finite menu with the released fused-goal
criterion. Every edge commits two actual five-control arrivals before the next
decision. The terminal controller is fixed by the archive's protocol; this is
an empirical finite-tree objective, not an estimate of full CEM deployment.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

import torch

from general_jepa.train_native_revision import load_host, native_attention


SEED = 0
# Frozen before new tree outcomes: exponent uses mean error over the official
# two-block, 384-coordinate SUM. Hard native candidate ranking is unchanged.
TEMPERATURE = 2 * 384.0
GROUNDING_WEIGHT = 0.1
LEARNING_RATE = 3e-4
CLIP_NORM = 1.0


def native_planner_cost(predicted, goal):
    """Exact JEPA.criterion with cost_last_n=2, intermediate weight=1."""
    if (predicted.ndim != 4 or goal.ndim != 2 or predicted.shape[0] != goal.shape[0]
            or predicted.shape[-1] != goal.shape[-1] or predicted.shape[2] < 2):
        raise ValueError("Expected full native predictions [B,C,H>=2,D] and fused goals [B,D]")
    return (predicted[:, :, -2:] - goal.detach()[:, None, None]).square().sum((-1, -2))


def _device_tree(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _device_tree(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_device_tree(item, device) for item in value]
    return value


def _finite_tensor(value, shape, label):
    if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
            or not value.is_floating_point() or not bool(value.isfinite().all()) or value.requires_grad):
        raise ValueError(f"Expected fixed, finite floating {label} with shape {shape}")


def validate_row(row):
    """Reject missing branches and targets before building a training graph."""
    _finite_tensor(row["goal"], (384,), "full fused Ant goal")
    _finite_tensor(row["history_latents"], (11, 384), "raw0-to-50 facts")
    _finite_tensor(row["history_actions"], (10, 40), "chronological five-control actions")
    if row["split"] not in {"fit", "dev"}:
        raise ValueError("Each tree needs an explicit fit/dev source role")
    counts = dict(decision_nodes=0, leaves=0, real_edges=0, receipt_blocks=10,
                  candidate_blocks=0, candidate_target_blocks=0, mixed_leaf_menus=0)

    def visit(node, depth):
        if depth:
            _finite_tensor(node["edge_actions"], (2, 40), "two committed controls")
            _finite_tensor(node["edge_observations"], (2, 384), "two real arrivals")
            counts["real_edges"] += 1
            counts["receipt_blocks"] += 2
        if depth == 2:
            if "candidate_actions" in node or "children" in node:
                raise ValueError("The bounded archive must stop making decisions after raw60")
            cost = node["terminal_cost"]
            if isinstance(cost, torch.Tensor):
                if cost.numel() != 1 or cost.requires_grad:
                    raise ValueError("Leaf costs are fixed scalar real outcomes")
                cost = float(cost)
            if cost not in (0, 1):
                raise ValueError("Ant leaf costs must be actual binary deadline failures")
            counts["leaves"] += 1
            return [float(cost)]
        from general_jepa.ant_activity_tree_data import planning_horizon

        horizon = planning_horizon(50 + 10 * depth)
        _finite_tensor(node["candidate_actions"], (2, horizon, 40), "complete binary native scheduled menu")
        children = node["children"]
        if not isinstance(children, list) or len(children) != 2:
            raise ValueError("Every declared finite-menu candidate requires a real child")
        actual, observed = node["candidate_actual"], node["candidate_observed"]
        if (not isinstance(actual, torch.Tensor) or actual.shape != (2, horizon, 384)
                or not actual.is_floating_point() or actual.requires_grad
                or not isinstance(observed, torch.Tensor) or observed.shape != (2, horizon)
                or observed.dtype != torch.bool or not bool(actual[observed].isfinite().all())):
            raise ValueError("Candidate grounding must identify genuinely observed native vectors")
        if not bool(observed[:, :2].all()):
            raise ValueError("Both committed blocks must ground the corresponding candidate")
        counts["decision_nodes"] += 1
        counts["candidate_blocks"] += 2 * horizon
        counts["candidate_target_blocks"] += int(observed.sum())
        costs = []
        for index, child in enumerate(children):
            torch.testing.assert_close(child["edge_actions"], node["candidate_actions"][index, :2],
                                       rtol=0, atol=0)
            torch.testing.assert_close(child["edge_observations"], actual[index, :2], rtol=0, atol=0)
            costs.extend(visit(child, depth + 1))
        counts["mixed_leaf_menus"] += int(min(costs) != max(costs))
        return costs

    costs = visit(row["root"], 0)
    if row.get("prefix_hit", False) and any(costs):
        raise ValueError("A genuinely settled prefix must retain success on every actual continuation")
    counts.update(leaf_costs=costs, has_choice_contrast=min(costs) != max(costs),
                  physical_target_blocks=counts["receipt_blocks"] + counts["candidate_target_blocks"])
    return counts


def load_archive(path):
    archive = torch.load(path, weights_only=True, map_location="cpu")
    if archive.get("schema") != "ant_real_activity_tree_v1":
        raise ValueError("Expected a real physical multi-decision Ant tree archive")
    protocol = archive["protocol"]
    required = dict(query_raw=50, deadline_raw=350, stride=5, commit_raw=10,
                    horizon=23, decisions=2, menu_size=2, cost_last_n=2)
    for key, value in required.items():
        if protocol.get(key) != value:
            raise ValueError(f"Real tree protocol must pin {key}={value}")
    if not protocol.get("fixed_leaf_continuation") or not protocol.get("candidate_definition"):
        raise ValueError("Tree coverage and fixed leaf continuation must be stated explicitly")
    # The collection stores each source once, in its declared source split.
    rows = archive["fit"] + archive["dev"]
    if not rows or any(not isinstance(row["source"], int) for row in rows):
        raise ValueError("Expected at least one identified real source")
    if len({row["source"] for row in rows}) != len(rows):
        raise ValueError("The bounded protocol uses one predeclared root per source")
    coverage = [dict(source=row["source"], split=row["split"], **validate_row(row)) for row in rows]
    fit_sources = {row["source"] for row in rows if row["split"] == "fit"}
    dev_sources = {row["source"] for row in rows if row["split"] == "dev"}
    if not fit_sources or not dev_sources or fit_sources.intersection(dev_sources):
        raise ValueError("Nonempty source-disjoint fit and dev roots are required")
    if sorted(protocol["fit_sources"]) != sorted(fit_sources) or sorted(protocol["dev_sources"]) != sorted(dev_sources):
        raise ValueError("Tree rows must exactly cover the predeclared source split")
    return dict(archive, rows=rows), coverage


def objective(model, row, *, temperature=TEMPERATURE, grounding_weight=GROUNDING_WEIGHT,
              checkpoint_forecast=False, checkpoint_receipts=False):
    """Recompute every real prefix and decision with one uninterrupted graph."""
    if not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(grounding_weight) or grounding_weight <= 0:
        raise ValueError("Temperature and grounding weight must be finite and positive")
    goal = row["goal"][None]
    state = model.initial(row["history_latents"][:1])
    grounding_terms, traces, decisions = [], {}, {}
    counts = dict(prefix_receipts=0, edge_receipts=0, candidate_blocks=0, candidate_targets=0)

    def ground(prediction, target):
        grounding_terms.extend((prediction - target).square().mean(-1).flatten().unbind())

    def commit(current, actions, observations, label, counter):
        for block, (action, observation) in enumerate(zip(actions, observations, strict=True), 1):
            if checkpoint_receipts and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                state_type = type(current)

                def received(hidden, anchor, command, active_goal, observed):
                    pending = model.prior(state_type(hidden, anchor), command, active_goal)
                    updated = model.receive(pending, observed)
                    return updated.hidden, pending.prediction

                hidden, prediction = checkpoint(received, current.hidden, current.anchor, action[None], goal,
                                                observation[None], use_reentrant=False)
                current = state_type(hidden, observation[None])
            else:
                pending = model.prior(current, action[None], goal)
                prediction = pending.prediction
                current = model.receive(pending, observation[None])
            ground(prediction, observation[None])
            if not torch.equal(current.anchor, observation[None]):
                raise RuntimeError("A factual commit must preserve the exact arrived native fact")
            traces[f"{label}/arrival{block}"] = current.hidden
            counts[counter] += 1
        return current

    state = commit(state, row["history_actions"], row["history_latents"][1:], "prefix", "prefix_receipts")

    def visit(node, current, label):
        if "terminal_cost" in node:
            return current.anchor.new_tensor(float(node["terminal_cost"]))
        candidates = node["candidate_actions"]
        predicted = model.rollout(current, candidates[None], goal, checkpoint_forecast=checkpoint_forecast)
        scores = native_planner_cost(predicted, goal)[0]
        probability = torch.softmax(-(scores - scores.min()) / temperature, dim=-1)
        observed = node["candidate_observed"]
        ground(predicted[0][observed], node["candidate_actual"][observed])
        counts["candidate_blocks"] += candidates.shape[0] * candidates.shape[1]
        counts["candidate_targets"] += int(observed.sum())
        values = []
        for index, child in enumerate(node["children"]):
            child_label = f"{label}/{index}"
            received = commit(current, child["edge_actions"], child["edge_observations"],
                              child_label, "edge_receipts")
            values.append(visit(child, received, child_label))
        child_values = torch.stack(values)
        value = (probability * child_values).sum()
        decisions[label] = dict(scores=scores, probability=probability, child_values=child_values, value=value)
        return value

    activity = visit(row["root"], state, "root")
    grounding = torch.stack(grounding_terms).mean()
    loss = activity + grounding_weight * grounding
    details = dict(traces=traces, decisions=decisions, counts=counts,
                   physical_target_blocks=len(grounding_terms), hidden_shape=list(state.hidden.shape))
    return loss, activity, grounding, details


def _number(tensor):
    return float(tensor.detach())


def _gradient_summary(gradient):
    if gradient is None:
        return dict(connected=False, l2=0.0)
    if not bool(gradient.isfinite().all()):
        raise FloatingPointError("Nonfinite native activity cotangent")
    return dict(connected=True, l2=_number(gradient.double().norm()))


def gradient_diagnostics(activity, details):
    """Separate later-decision credit from the root's own score derivative."""
    trace = details["traces"]
    eligible = {name: hidden for name, hidden in trace.items() if hidden.requires_grad}
    gradients = torch.autograd.grad(activity, tuple(eligible.values()), retain_graph=True, allow_unused=True)
    full = {name: _gradient_summary(gradient) for name, gradient in zip(eligible, gradients, strict=True)}
    root = details["decisions"]["root"]
    later_only = (root["probability"].detach() * root["child_values"]).sum()
    first_receipts = {name: value for name, value in eligible.items()
                      if name.startswith("root/") and name.count("/") == 2}
    if later_only.requires_grad:
        gradients = torch.autograd.grad(later_only, tuple(first_receipts.values()), retain_graph=True, allow_unused=True)
        later = {name: _gradient_summary(gradient) for name, gradient in zip(first_receipts, gradients, strict=True)}
    else:
        later = {name: dict(connected=False, l2=0.0) for name in first_receipts}
    return dict(full_activity=full, later_decisions_at_first_edge_receipts=later)


def _decision_record(details):
    rows = {}

    def chosen_cost(label):
        decision = details["decisions"][label]
        picked = int(decision["scores"].argmin())
        child_label = f"{label}/{picked}"
        return (chosen_cost(child_label) if child_label in details["decisions"]
                else _number(decision["child_values"][picked]))

    for label, decision in details["decisions"].items():
        rows[label] = dict(scores=decision["scores"].detach().cpu().tolist(),
                           probabilities=decision["probability"].detach().cpu().tolist(),
                           expected_true_continuation_costs=decision["child_values"].detach().cpu().tolist(),
                           expected_cost=_number(decision["value"]),
                           picked=int(decision["scores"].argmin()))
    return dict(nodes=rows, hard_policy_actual_cost=chosen_cost("root"))


@torch.no_grad()
def evaluate(model, rows, device, *, temperature, grounding_weight):
    model.eval()
    results = []
    for original in rows:
        row = _device_tree(original, device)
        loss, activity, grounding, details = objective(model, row, temperature=temperature,
                                                     grounding_weight=grounding_weight)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite heldout native objective")
        results.append(dict(source=row["source"], loss=_number(loss), activity=_number(activity),
                            grounding=_number(grounding), **_decision_record(details)))
    return results


def train_condition(archive, mechanism, device, output, *, temperature, grounding_weight,
                    learning_rate, clip_norm, checkpoint_forecast, checkpoint_receipts):
    from general_jepa.stateful_jepa import HiddenContinuationJEPA

    print(json.dumps(dict(mechanism=mechanism, phase="loading_released_host", seed=SEED)), flush=True)
    torch.manual_seed(SEED)
    host = load_host("ant", device)
    model = HiddenContinuationJEPA(host, visual_dim=256, memory_tokens=2, lora_rank=4,
                                   mechanism=mechanism).train()
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    optimizer = torch.optim.AdamW(parameters.values(), lr=learning_rate)
    fit = [row for row in archive["rows"] if row["split"] == "fit"]
    dev = [row for row in archive["rows"] if row["split"] == "dev"]
    started = time.perf_counter()
    records = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with native_attention("ant"):
        print(json.dumps(dict(mechanism=mechanism, phase="dev_before", roots=len(dev))), flush=True)
        before = evaluate(model, dev, device, temperature=temperature, grounding_weight=grounding_weight)
        for step, original in enumerate(fit, 1):
            model.train()
            row = _device_tree(original, device)
            optimizer.zero_grad(set_to_none=True)
            step_started = time.perf_counter()
            print(json.dumps(dict(mechanism=mechanism, phase="fit_tree", step=step, source=row["source"])), flush=True)
            loss, activity, grounding, details = objective(
                model, row, temperature=temperature, grounding_weight=grounding_weight,
                checkpoint_forecast=checkpoint_forecast, checkpoint_receipts=checkpoint_receipts)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite {mechanism} objective on source {row['source']}")
            diagnostics = gradient_diagnostics(activity, details)
            loss.backward()
            missing = [name for name, value in parameters.items() if value.grad is None]
            invalid = [name for name, value in parameters.items()
                       if value.grad is not None and not bool(value.grad.isfinite().all())]
            if missing or invalid:
                raise FloatingPointError(f"Disconnected parameters {missing}; nonfinite gradients {invalid}")
            gradient = float(torch.nn.utils.clip_grad_norm_(list(parameters.values()), clip_norm,
                                                           error_if_nonfinite=True))
            optimizer.step()
            if any(not bool(value.isfinite().all()) for value in parameters.values()):
                raise FloatingPointError("Optimizer produced a nonfinite trainable tensor")
            record = dict(step=step, source=row["source"], loss=_number(loss), activity=_number(activity),
                          grounding=_number(grounding), counts=details["counts"],
                          physical_target_blocks=details["physical_target_blocks"],
                          hidden_shape=details["hidden_shape"], gradient=diagnostics,
                          gradient_preclip_l2=gradient, clip_applied=gradient > clip_norm,
                          seconds=time.perf_counter() - step_started, **_decision_record(details))
            records.append(record)
            print(json.dumps(dict(mechanism=mechanism, **record), allow_nan=False), flush=True)
        print(json.dumps(dict(mechanism=mechanism, phase="dev_after", roots=len(dev))), flush=True)
        after = evaluate(model, dev, device, temperature=temperature, grounding_weight=grounding_weight)
    checkpoint = output / f"{mechanism}.pt"
    torch.save(dict(schema="ant_hidden_activity_tree_checkpoint_v1", mechanism=mechanism, seed=SEED,
                    visual_dim=256, sensor_dim=384, memory_tokens=2, lora_rank=4,
                    parameters={name: value.detach().cpu() for name, value in parameters.items()}), checkpoint)
    result = dict(mechanism=mechanism, optimizer_steps=len(records), fit_source_order=[row["source"] for row in fit],
                  trainable_tensors=len(parameters), trainable_parameters=sum(value.numel() for value in parameters.values()),
                  native_blocks=len(model.native.transformer.layers),
                  private_predictor_evaluations_per_block=2,
                  receipt_computation=("exact issued sensor Jacobian and (I+GG^T) solve" if mechanism == "incremental"
                                       else "one shared self-consistency/physical VJP clamp"),
                  dev_before=before, fit=records, dev_after=after, seconds=time.perf_counter() - started,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  checkpoint=str(checkpoint))
    del model, host, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mechanisms", nargs="+", choices=("incremental", "joint"), default=("incremental", "joint"))
    parser.add_argument("--checkpoint-forecast", action="store_true")
    parser.add_argument("--checkpoint-receipts", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if len(set(args.mechanisms)) != len(args.mechanisms):
        parser.error("Each matched condition may run only once")
    archive, coverage = load_archive(args.data)
    if not any(row["split"] == "fit" and row["has_choice_contrast"] for row in coverage):
        raise ValueError("All fit leaf costs are constant: no real activity-choice learning signal; training not started")
    torch.set_num_threads(2)
    device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75, device)
    args.output.mkdir(parents=True)
    report = dict(schema="ant_hidden_activity_tree_training_v1", data=str(args.data), seed=SEED,
                  device=str(device), protocol=archive["protocol"], coverage=coverage,
                  temperature=TEMPERATURE, grounding_weight=GROUNDING_WEIGHT, learning_rate=LEARNING_RATE,
                  temperature_rule="frozen before tree outcomes:2*384; softmax exponent normalizes the official last2 SUM by its coordinate count",
                  clip_norm=CLIP_NORM, memory_tokens=2, lora_rank=4,
                  checkpoint_forecast=args.checkpoint_forecast,
                  checkpoint_receipts=args.checkpoint_receipts,
                  scoring="released JEPA.criterion: squared-error SUM, full fused384 goal, last2 of scheduled H18/H17",
                  grounding="mean native-vector MSE over prefix precommit, every real edge precommit, and observed candidate blocks",
                  limitations=["One complete bounded fit pass; source-disjoint dev is a diagnostic, not an independent formal evaluation.",
                               "Finite binary softmax tree covers two decisions; fixed leaf continuation is a hybrid protocol.",
                               "No choice contrast means zero activity learning signal; these roots are retained.",
                               "Equal menus, hidden width, native blocks and transition budgets do not imply equal derivative wall time.",
                               "This run does not establish convergence, sustained goal-directed preparation, or full-activity CEM gains."],
                  conditions=[])
    started = time.perf_counter()
    for mechanism in args.mechanisms:
        report["conditions"].append(train_condition(
            archive, mechanism, device, args.output, temperature=TEMPERATURE, grounding_weight=GROUNDING_WEIGHT,
            learning_rate=LEARNING_RATE, clip_norm=CLIP_NORM, checkpoint_forecast=args.checkpoint_forecast,
            checkpoint_receipts=args.checkpoint_receipts))
        report["seconds"] = time.perf_counter() - started
        with (args.output / "REPORT.json").open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(report=str(args.output / "REPORT.json"), seconds=report["seconds"])), flush=True)


if __name__ == "__main__":
    main()
