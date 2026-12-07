"""Run common Stage 3 causal controls against the frozen native planner paths."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from .lewm_rollout import _native_module
from .stage3_env import load_panel, open_episode
from .tension_flow import TensionJEPA, _path_cost


ARMS = {
    "native_terminal": ("terminal", None),
    "euclidean_path": ("historical_path", None),
    "euclidean_path_warm": ("historical_path", None),
    "memoryless_field": ("path", "zero"),
    "full_tension_armA": ("A", "full"),
    "full_tension_armB": ("B", "full"),
    "shuffled_context_armA": ("A", "shuffled"),
    "shuffled_context_armB": ("B", "shuffled"),
}
FOURROOM_LOCAL_CASES = (24, 32, 40, 48)
FOURROOM_LOCAL_CANDIDATES = 32
FOURROOM_LOCAL_UPDATES = 20


def load_model(task, checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["task"] != task or saved["steps"] != 256:
        raise ValueError("Expected this task's completed Stage 2 checkpoint")
    host = _native_module("gile_lewm").make_host(task, device)
    model = TensionJEPA(host, saved["scale"].to(device), **saved["model_kwargs"])
    expected = {key for key in model.state_dict() if key != "scale" and not key.startswith("host.")}
    if set(saved["learned"]) != expected:
        raise ValueError("Checkpoint learned parameters differ from the locked model")
    model.load_state_dict(saved["learned"], strict=False)
    return model.eval().requires_grad_(False)


def physical_rollout(model, context, actions):
    return context.repeat_interleave(len(actions)).rollout(actions, model.host.predict)


def native_cost(path, goal, last_n):
    return (path[:, -last_n:] - goal[:, None]).square().sum(dim=(-2, -1))


def historical_euclidean_cost(path, goal):
    values = 0.5 * (path - goal[:, None]).square().sum(-1)
    return values[:, -1] + 0.2 * values[:, :-1].sum(-1)


def score(model, context, work, goal, actions, consumer, last_n):
    if consumer == "A":
        return model.forecast(context, work, actions[None], goal).modulated_cost[0]
    physical = physical_rollout(model, context, actions)
    if consumer == "B":
        values = 2 * model.star_potential(physical[None], goal, work)[0] / model.dim
        return _path_cost(values)
    if consumer == "terminal":
        return native_cost(physical, goal, last_n)
    if consumer == "historical_path":
        return historical_euclidean_cost(physical, goal)
    return _path_cost(((physical - goal[:, None]) / model.scale).square().mean(-1))


@torch.no_grad()
def cem_plan(objective, shape, goal, spec, generator, warm):
    mean = goal.new_zeros(shape)
    if warm is not None:
        count = min(len(warm), len(mean))
        mean[:count] = warm[:count]
    scale = torch.ones_like(mean)
    for _ in range(spec.iterations):
        noise = torch.randn((spec.candidates, *shape), generator=generator, dtype=goal.dtype)
        actions = noise.to(goal.device) * scale + mean
        actions[0] = mean
        costs = objective(actions)
        if not torch.isfinite(costs).all():
            raise FloatingPointError("Nonfinite CEM cost")
        elite = actions[costs.topk(spec.elites, largest=False).indices]
        mean, scale = elite.mean(0), elite.std(0, correction=0)
    return mean, spec.iterations


def gradient_plan(objective, shape, goal, spec, generator, queue, chunk):
    """Equivalent candidate-wise gradient decomposition of the released flat solver."""
    width = shape[-1]
    if queue is None:
        mean, std, bounds = goal.new_zeros(width), goal.new_ones(width), None
    else:
        mean = queue.mean(0)
        std = queue.std(0, correction=0).clamp_min(1e-4)
        bounds = torch.quantile(queue, 0.02, dim=0), torch.quantile(queue, 0.98, dim=0)
    candidates = mean.expand(spec.candidates, *shape).clone()
    candidates[1:] += torch.randn(candidates[1:].shape, generator=generator, device=goal.device) * std
    candidates.requires_grad_()
    optimizer = torch.optim.AdamW([candidates], lr=spec.learning_rate)
    best, stopped = float("inf"), 0
    for n in range(spec.iterations):
        chunk_results = []
        for start in range(0, spec.candidates, chunk):
            chosen = candidates[start:start + chunk]
            costs = objective(chosen)
            costs.sum().backward()
            chunk_results.append(costs.detach())
        all_costs = torch.cat(chunk_results)
        if not torch.isfinite(all_costs).all() or not torch.isfinite(candidates.grad).all():
            raise FloatingPointError("Nonfinite gradient planner cost")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if bounds is not None:
            with torch.no_grad():
                candidates.clamp_(*bounds)
        current = float(all_costs.min())
        if best - current > 0.01 * max(abs(best), 1e-12) or n == 0:
            best, stopped = current, 0
        else:
            stopped += 1
            if n + 1 >= 30 and stopped >= 5:
                break
    with torch.no_grad():
        costs = torch.cat([objective(part) for part in candidates.split(chunk)])
        if not torch.isfinite(costs).all():
            raise FloatingPointError("Nonfinite final gradient planner cost")
        return candidates[costs.argmin()].detach(), n + 1


def donor_indices(cases):
    donors = []
    for index, case in enumerate(cases):
        alternatives = list(range(index + 1, len(cases))) + list(range(index))
        distinct = next((pos for pos in alternatives
                         if cases[pos]["source_episode"] != case["source_episode"]), None)
        if distinct is None:
            raise ValueError("Matched shuffled evaluation needs independent donor sources")
        donors.append(distinct)
    return donors


def outcomes(flags, initial):
    successes = np.flatnonzero(flags)
    first = 0 if initial else int(successes[0] + 1) if len(successes) else None
    final = bool(flags[-1])
    after_hit = ([True, *flags] if initial else flags[first - 1:]) if first is not None else None
    dwell = None if after_hit is None else float(np.mean(after_hit))
    return dict(first_step=first, first_hit=first is not None, final_success=final,
                dwell_ratio_after_first=dwell, never_hit=first is None,
                hit_final_out=first is not None and not final)


def run_episode(task, spec, case, interval, arm, model, donor, chunk):
    consumer, state_mode = ARMS[arm]
    host = model.host
    context_type = _native_module("lewm_context").LatentContext
    gradient = spec.elites is None
    queue = None
    if gradient:
        current_queue = host.model.get_latent_action_queue()
        if torch.is_tensor(current_queue) and current_queue.numel():
            queue = current_queue.detach()
    device = model.scale.device
    generator = torch.Generator(device=device if gradient else "cpu").manual_seed(spec.seed)
    warm_enabled = spec.native_warm_start and arm != "euclidean_path"
    warm = None
    raw_step = 0
    flags, planned, observed_states, issued = [], [], [], []
    planner_trace, receipt_trace, work_trace = [], [], []
    with open_episode(task, case) as env:
        initial = env.initial_success
        goal = host.encode_rgb(env.goal_rgb[None])
        context = context_type.start(host.encode_rgb(env.initial_rgb[None]), host.history_length)
        zero = model.initial_work(goal)
        work = zero
        shadow_work = zero
        if donor is not None:
            donor = torch.as_tensor(donor, device=device, dtype=zero.dtype)
            expected = (spec.raw_budget // spec.observation_interval + 1, model.work_dim)
            if donor.shape != expected:
                raise ValueError(f"Expected donor work with shape {expected}")
        observed_states.append(env.state())
        work_trace.append(work[0].cpu().numpy().copy())
        while raw_step < spec.raw_budget:
            horizon = spec.planning_horizon(raw_step, interval)
            width = spec.observation_interval
            start_block = raw_step // width
            if donor is not None:
                work = donor[start_block:start_block + 1]
            def objective(actions):
                return score(model, context, work, goal, actions, consumer, spec.native_cost_last_n)
            if gradient:
                choice, steps = gradient_plan(objective, (horizon, host.action_dim), goal, spec,
                                              generator, queue, chunk)
            else:
                choice, steps = cem_plan(objective, (horizon, host.action_dim), goal, spec,
                                         generator, warm if warm_enabled else None)
            with torch.no_grad():
                if state_mode in ("full", "shuffled", "zero"):
                    forecast = model.forecast(context, work, choice[None, None], goal)
                    offset = float(forecast.offset.square().mean().sqrt()) if consumer == "A" else 0.0
                    cost = float({"A": forecast.modulated_cost, "B": forecast.star_cost,
                                  "path": forecast.native_cost}[consumer].item())
                    unmodulated_cost = float(forecast.native_cost.item())
                    if state_mode == "zero":
                        if not (torch.equal(work, zero) and torch.equal(forecast.physical, forecast.modulated)
                                and torch.equal(forecast.native_cost, forecast.star_cost)):
                            raise RuntimeError("Zero-work intervention violated the frozen neutral-recovery contract")
                else:
                    path = physical_rollout(model, context, choice[None])
                    unmodulated_cost = float(_path_cost(
                        ((path - goal[:, None]) / model.scale).square().mean(-1)).item())
                    cost = (float(historical_euclidean_cost(path, goal).item())
                            if consumer == "historical_path"
                            else float(native_cost(path, goal, spec.native_cost_last_n).item()))
                    offset = None
                shadow_cost = (float(score(model, context, shadow_work, goal, choice[None], consumer,
                                           spec.native_cost_last_n).item()) if donor is not None else None)
                planner_trace.append(dict(raw_step=raw_step, horizon=horizon, iterations=steps,
                                          chosen_cost=cost, objective_physical_scale=unmodulated_cost,
                                          same_action_cost_minus_zero=(cost - unmodulated_cost
                                                                       if state_mode is not None else None),
                                          same_action_cost_minus_recipient=(cost - shadow_cost
                                                                            if shadow_cost is not None else None),
                                          offset_rms=offset, work_rms=float(work.square().mean().sqrt())))
                count = min(interval // width, horizon, (spec.raw_budget - raw_step) // width)
                if count < 1:
                    raise RuntimeError("Stage 3 expects complete native action blocks")
                controls = (choice[:count].unflatten(-1, (host.frameskip, 2)) * host.action_std
                            + host.action_mean).cpu().numpy()
                for block in controls:
                    applied = np.stack([env.applied(command) for command in block])
                    action = host.pack_actions(applied[None])
                    event = None
                    if state_mode is not None:
                        if donor is not None:
                            idx = raw_step // width
                            work = donor[idx:idx + 1]
                        event = model.prepare(context, work, action, goal)
                    shadow_event = (model.prepare(context, shadow_work, action, goal)
                                    if donor is not None else None)
                    prior = event.prior if event is not None else context.prior(action, host.predict)
                    for command, actual in zip(block, applied, strict=True):
                        flags.append(env.step(actual))
                        planned.append(command.copy())
                        issued.append(actual.copy())
                        observed_states.append(env.state())
                        raw_step += 1
                    actual = host.encode_rgb(env.observe()[None])
                    if event is None:
                        context = context.commit(action, actual)
                    else:
                        feedback = model.receive(event, actual)
                        context = feedback.context
                        if donor is not None:
                            shadow_work = model.receive(shadow_event, actual).work
                            idx = raw_step // width
                            work = donor[idx:idx + 1]
                        else:
                            work = feedback.work if state_mode == "full" else zero
                    work_trace.append(work[0].cpu().numpy().copy())
                    receipt_trace.append(dict(
                        raw_step=raw_step,
                        innovation_rms=float((actual - prior).square().mean().sqrt()),
                        innovation_standardized_rms=float(((actual - prior) / model.scale).square().mean().sqrt()),
                        basis_rank=(int(torch.linalg.matrix_rank(event.basis).item())
                                    if event is not None else None),
                        projected_standardized_rms=(float(feedback.projected_innovation.square().mean().sqrt())
                                                    if event is not None else None),
                        work_rms=float(work.square().mean().sqrt()),
                    ))
                warm = choice[count:].detach()
    row = dict(episode=case["episode"], source_episode=case["source_episode"], h=interval, arm=arm,
               steps=raw_step, first_replan_history_size=1, plans=planner_trace,
               receipts=receipt_trace, **outcomes(flags, initial))
    trace = dict(states=np.asarray(observed_states), planned_raw=np.asarray(planned),
                 executed_raw=np.asarray(issued), success=np.asarray(flags, dtype=bool),
                 work=np.asarray(work_trace))
    return row, trace


def case_paths(output, interval, arm, case_id):
    stem = output / "cases" / f"h{interval:02d}_{arm}_ep{case_id:03d}"
    return stem.with_suffix(".json"), stem.with_suffix(".npz")


def write_json(path, data):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def write_case(output, interval, arm, case_id, row, trace):
    row_path, trace_path = case_paths(output, interval, arm, case_id)
    pending = trace_path.with_suffix(".pending.npz")
    np.savez_compressed(pending, **trace)
    pending.replace(trace_path)
    row["trace"] = trace_path.relative_to(output).as_posix()
    write_json(row_path, row)


def mean_or_none(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def summarize(output):
    groups, rows, pairs = defaultdict(list), {}, []
    for path in sorted((output / "cases").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        groups[row["h"], row["arm"]].append(row)
        rows[row["h"], row["arm"], row["episode"]] = row
    summary = []
    for (h, arm), cases in sorted(groups.items()):
        plans = [p for row in cases for p in row["plans"]]
        receipts = [p for row in cases for p in row["receipts"]]
        n = len(cases)
        first = sum(row["first_hit"] for row in cases)
        final = sum(row["final_success"] for row in cases)
        miss = sum(row["never_hit"] for row in cases)
        loss = sum(row["hit_final_out"] for row in cases)
        summary.append(dict(h=h, arm=arm, n=n, first=first, final=final,
                            first_hit_rate=first/n, final_success_rate=final/n,
                            mean_dwell_given_hit=mean_or_none(row["dwell_ratio_after_first"] for row in cases),
                            never_hit=miss, hit_final_out=loss,
                            never_hit_rate=miss/n, hit_final_out_rate=loss/n,
                            mean_plan_iterations=mean_or_none(p["iterations"] for p in plans),
                            mean_innovation_rms=mean_or_none(p["innovation_rms"] for p in receipts),
                            mean_basis_rank=mean_or_none(p["basis_rank"] for p in receipts),
                            mean_offset_rms=mean_or_none(p["offset_rms"] for p in plans),
                            mean_same_action_abs_cost_delta_from_zero=mean_or_none(
                                None if p["same_action_cost_minus_zero"] is None else
                                abs(p["same_action_cost_minus_zero"]) for p in plans),
                            mean_same_action_abs_cost_delta_from_recipient=mean_or_none(
                                None if p["same_action_cost_minus_recipient"] is None else
                                abs(p["same_action_cost_minus_recipient"]) for p in plans)))
    for (h, arm, case), full in rows.items():
        if not arm.startswith("full_tension"):
            continue
        for control in ("memoryless_field", "shuffled_context_arm" + arm[-1]):
            other = rows.get((h, control, case))
            if other is None:
                continue
            with np.load(output / full["trace"], allow_pickle=False) as a, np.load(
                    output / other["trace"], allow_pickle=False) as b:
                diff = a["executed_raw"] - b["executed_raw"]
                altered = np.flatnonzero(np.any(np.abs(diff) > 1e-6, axis=-1))
            one = {p["raw_step"]: p["objective_physical_scale"] for p in full["plans"]}
            two = {p["raw_step"]: p["objective_physical_scale"] for p in other["plans"]}
            shared = sorted(one.keys() & two.keys())
            pairs.append(dict(h=h, episode=case, full=arm, control=control,
                              first_action_difference_raw=(int(altered[0] + 1) if len(altered) else None),
                              executed_action_rms=float(np.sqrt(np.mean(np.square(diff)))),
                              per_replan_physical_cost_difference=[dict(raw_step=k, difference=one[k] - two[k])
                                                                   for k in shared]))
    write_json(output / "SUMMARY.json", dict(summary=summary, paired_closed_loop_comparisons=pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("pusht", "fourroom"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gradient-chunk", type=int, default=25,
                        help="Memory batching only; each optimizer step still evaluates all candidates")
    parser.add_argument("--phase", choices=("all", "full", "controls", "shuffled"), default="all")
    parser.add_argument("--case-limit", type=int, help="Explicit partial panel for smoke tests")
    parser.add_argument("--interval", type=int, help="Explicit partial set of intervals")
    parser.add_argument("--run-limit", type=int,
                        help="Commit at most this many new case/arm rows this invocation without changing the panel")
    parser.add_argument("--local-fourroom-smoke", action="store_true",
                        help="Use the four fixed local FourRoom tasks and reduced planning budget")
    args = parser.parse_args()
    if args.gradient_chunk < 1:
        parser.error("--gradient-chunk must be positive")
    if args.run_limit is not None and args.run_limit < 1:
        parser.error("--run-limit must be positive")
    if args.local_fourroom_smoke and (args.task != "fourroom" or args.case_limit is not None):
        parser.error("The local FourRoom smoke preset fixes its task and its four case IDs")
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    spec, cases, provenance = load_panel(args.task)
    optimizer_note = ("FourRoom uses the released decreasing horizon and 90-iteration AdamW ceiling "
                      "with native early stop; gradients sum over all candidates before each optimizer step.")
    if args.local_fourroom_smoke:
        lookup = {case["episode"]: case for case in cases}
        cases = [lookup[episode] for episode in FOURROOM_LOCAL_CASES]
        spec = replace(spec, candidates=FOURROOM_LOCAL_CANDIDATES, iterations=FOURROOM_LOCAL_UPDATES)
        provenance = dict(provenance, local_smoke=True, episode_count=len(cases),
                          published_candidates=200, published_max_iterations=90,
                          selection="Fixed ordinals 24, 32, 40, 48; outside the earlier local 0–23 panels")
        optimizer_note = ("Local smoke uses the released decreasing horizon and AdamW with 32 candidates "
                          "and 20 updates, shared across every arm. The early-stop minimum of 30 "
                          "is above this local ceiling, so each solve runs all 20 updates.")
    if args.case_limit is not None:
        if not 1 <= args.case_limit <= len(cases):
            parser.error("--case-limit must select at least one and at most all cases")
        cases = cases[:args.case_limit]
    if args.interval is not None and args.interval not in spec.replan_intervals:
        parser.error("--interval must be part of the declared evaluation")
    intervals = spec.replan_intervals if args.interval is None else (args.interval,)
    full_arms = [name for name in ARMS if name.startswith("full_")]
    shuffled_arms = [name for name in ARMS if name.startswith("shuffled_")]
    control_arms = [name for name in ARMS if name not in full_arms + shuffled_arms
                    and (args.task == "pusht" or name != "euclidean_path_warm")]
    arms = {"all": full_arms + control_arms + shuffled_arms, "full": full_arms,
            "controls": control_arms, "shuffled": shuffled_arms}[args.phase]
    donors = donor_indices(cases) if any(arm.startswith("shuffled_") for arm in arms) else None
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cases").mkdir(exist_ok=True)
    protocol = dict(task=args.task, checkpoint=str(args.checkpoint.resolve()), cases=[c["episode"] for c in cases],
                    h=list(intervals), settings=json.loads(json.dumps(asdict(spec))), provenance=provenance,
                    planned_arms=full_arms + control_arms + shuffled_arms,
                    euclidean_path="Historical unweighted half-squared Euclidean cost, terminal plus 0.2 sum of intermediates.",
                    model_path="Innovation RMS standardized squared distance, terminal plus 0.2 mean intermediate. This is the exact zero-work Arm A/B score.",
                    intervention="Zero work at every boundary or use a prior aligned full episode from a different source. A read-only recipient shadow receives the same factual actions to isolate the planning-cost effect of swapping work.",
                    optimizer=optimizer_note,
                    continuation="Roll through the declared deadline after first hit, keeping the benchmark success predicate.")
    protocol_path = args.output / "PROTOCOL.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Cannot resume an output created with a different protocol")
    write_json(protocol_path, protocol)
    model = load_model(args.task, args.checkpoint, args.device)
    new_rows = 0

    def execute(interval, arm, index):
        nonlocal new_rows
        if args.run_limit is not None and new_rows >= args.run_limit:
            return False
        case = cases[index]
        row_path, trace_path = case_paths(args.output, interval, arm, case["episode"])
        if row_path.is_file() and trace_path.is_file():
            return True
        history, donor = None, None
        if arm.startswith("shuffled_"):
            source = cases[donors[index]]
            donor = source["episode"]
            full_arm = "full_tension_arm" + arm[-1]
            if args.phase == "all" and not execute(interval, full_arm, donors[index]):
                return False
            if args.run_limit is not None and new_rows >= args.run_limit:
                return False
            _, source_trace = case_paths(args.output, interval, full_arm, donor)
            with np.load(source_trace, allow_pickle=False) as data:
                history = data["work"]
        started = time.perf_counter()
        row, trace = run_episode(args.task, spec, case, interval, arm, model, history, args.gradient_chunk)
        row.update(donor_episode=donor, wall_seconds=time.perf_counter() - started)
        write_case(args.output, interval, arm, case["episode"], row, trace)
        new_rows += 1
        print(json.dumps({key: row[key] for key in ("episode", "h", "arm", "first_hit",
              "final_success", "wall_seconds")}), flush=True)
        return True

    for interval in intervals:
        for index in range(len(cases)):
            for arm in arms:
                if not execute(interval, arm, index):
                    summarize(args.output)
                    return
            if index == 0 or (index + 1) % 8 == 0:
                summarize(args.output)
        summarize(args.output)


if __name__ == "__main__":
    main()
