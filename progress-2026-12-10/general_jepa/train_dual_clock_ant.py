"""Bounded, source-disjoint learning on the real Ant crossed-control archive.

The complete raw50--350 control tapes and original outcomes are retained.
This is a fixed-menu objective and does not estimate online closed-loop return.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from general_jepa.native_revision_data import load_revision_data
from general_jepa.stateful_jepa import DualClockJEPA, DualClockState
from general_jepa.train_native_revision import load_host, native_attention

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "general_jepa/results/zero_drift_additive_potential_20261208/NATIVE_REVISION_ANT_DATA.pt"
OUT = ROOT / "general_jepa/results/dual_clock_20261210"
FIT = (1559, 1560, 1561, 1562)
DEV = (1571, 1572)
TEMPERATURE = 256.0
SEED = 19


def select_rows(packet):
    selected = {}
    for split, sources in (("fit", FIT), ("dev", DEV)):
        selected[split] = []
        for source in sources:
            rows = sorted((r for r in packet[split]
                           if r["source"] == source and r["goal_id"] == source
                           and not r["goal_settled"]
                           and bool(r["goal_hit"].any()) and not bool(r["goal_hit"].all())),
                          key=lambda row: row["history"])
            if len(rows) < 2:
                raise ValueError(f"Source {source} has fewer than two predeclared mixed menus")
            selected[split].extend(rows[:2])
    return selected


def prepare(row, device):
    row = {name: value.to(device) if isinstance(value, torch.Tensor) else value
           for name, value in row.items()}
    # Original archive stores only image goal. No goal proprio was observed.
    row["goal_full"] = F.pad(row["goal"], (0, 128))[None]
    return row


def replay(model, row, shift=None, need_prefix_predictions=True):
    goal = row["goal_full"]
    state = model.initial(row["history_latents"][:1], goal)
    if shift is not None:
        state = DualClockState(state.hidden + shift, state.anchor, state.ticks)
    initial = state.hidden
    losses = []
    for action, observation in zip(row["history_actions"], row["history_latents"][1:], strict=True):
        pending = model.prior(state, action[None], goal)
        if need_prefix_predictions:
            losses.append((pending.prediction - observation[None]).square().mean())
        state = model.receive(pending, observation[None])
    return state, losses, initial


def loss_and_metrics(model, row, activity_weight, *, shift=None, checkpoint=True):
    state, prefix_losses, initial = replay(model, row, shift)
    forecast = model.rollout(state, row["candidate_actions"][None], row["goal_full"],
                             checkpoint_forecast=checkpoint)
    cost = 1 - row["goal_hit"].to(forecast.dtype)
    # Existing crossed-transition protocol scores all 60 blocks by minimum
    # squared native visual distance; exponent uses 256 effective dimensions.
    distances = (forecast[0, :, :, :256] - row["goal"][None, None]).square().sum(-1)
    scores = distances.amin(-1)
    nearest_blocks = distances.detach().argmin(-1)
    probabilities = torch.softmax(-scores / TEMPERATURE, dim=0)
    activity = torch.dot(probabilities, cost)
    real = torch.cat((row["actual_first"][:, None], row["actual_later"]), dim=1)
    available = F.pad(row["actual_later_mask"], (1, 0), value=True)
    candidate_errors = (forecast[0] - real).square().mean(-1)[available]
    grounding = (torch.stack(prefix_losses).sum() + candidate_errors.sum()) / (
        len(prefix_losses) + len(candidate_errors))
    pairs = cost[:, None] < cost[None, :]
    pair_accuracy = (scores[:, None] < scores[None, :])[pairs].float().mean()
    return activity_weight * activity + .1 * grounding, dict(
        activity=activity, grounding=grounding, scores=scores, nearest_blocks=nearest_blocks,
        probabilities=probabilities,
        hit=1 - cost[scores.argmin()], pair_accuracy=pair_accuracy,
        truth=cost, ticks=state.ticks, observed_candidates=int(available.sum()),
        initial_hidden=initial)


def scalar_metrics(metrics):
    return {name: (value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value)
            for name, value in metrics.items()}


def directional_check(model, row):
    state = model.initial(row["history_latents"][:1], row["goal_full"])
    generator = torch.Generator(device="cpu").manual_seed(90210)
    direction = torch.randn(state.hidden.shape, generator=generator).to(state.hidden)
    direction = direction / direction.norm()
    zero = torch.zeros_like(state.hidden, requires_grad=True)
    sigma = .01
    _, report = loss_and_metrics(model, row, 1., shift=zero)
    gradient, = torch.autograd.grad(report["activity"], zero)
    analytic = float((gradient * direction).sum())
    with torch.no_grad():
        _, plus = loss_and_metrics(model, row, 1., shift=sigma * direction, checkpoint=False)
        _, minus = loss_and_metrics(model, row, 1., shift=-sigma * direction, checkpoint=False)
    finite = float((plus["activity"] - minus["activity"]) / (2 * sigma))
    return dict(direction_seed=90210, sigma=sigma, analytic=analytic, finite_difference=finite,
                dtype=str(state.hidden.dtype), absolute_error=abs(analytic-finite),
                relative_error=abs(analytic-finite) / max(abs(analytic), 1e-30),
                scores=report["scores"].detach().cpu().tolist(),
                nearest_blocks=report["nearest_blocks"].detach().cpu().tolist(),
                note="One original-goal real-outcome menu; fixed factual replay")


def run(args):
    torch.manual_seed(0)
    device = torch.device(args.device)
    packet = load_revision_data(args.packet)
    selected = select_rows(packet)
    rows = {name: [prepare(row, device) for row in group] for name, group in selected.items()}
    model = DualClockJEPA(load_host("ant", device), visual_dim=256,
                          mechanism="event" if args.arm == "event_task" else "dual").to(device)
    trainable_before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()
                        if p.requires_grad}
    if args.double:
        model.double()
        # The released action encoder explicitly casts input to float32.
        # It is frozen, so preserve its native precision while checking the
        # continuous state and predictor in float64.
        from types import MethodType
        model.host.model.action_encoder.float()
        model.host.model.action_embed.float()
        def action_embedding(host, packed):
            encoded = host.model.action_encoder(packed)
            return host.model.action_embed(encoded).double()
        model.host.action_embedding = MethodType(action_embedding, model.host)
        for group in rows.values():
            for row in group:
                for name, value in row.items():
                    if isinstance(value, torch.Tensor) and value.is_floating_point():
                        row[name] = value.double()
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-4)
    activity_weight = 0. if args.arm == "dual_physical" else 1.
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "_fp64_check.json" if args.double else ("_fp32_check.json" if args.directional_only else "_learning.json")
    output = OUT / (args.arm + suffix)
    trace = dict(arm=args.arm, seed=0, temperature=TEMPERATURE,
                 initial_goal="visual 256; remaining 128 goal coordinates zero placeholders",
                 factual_history="raw0 to raw50, 10 actual 5-control blocks",
                 objective="real raw350 outcome, original goal, fixed archived 60-block control tapes",
                 selected={name: [{"source": x["source"], "history": x["history"]} for x in group]
                           for name, group in selected.items()},
                 steps=[], final_eval={})
    trace["trainable_precision_conversion_max_abs"] = max(
        float((p.detach().cpu().double() - trainable_before[name].double()).abs().max())
        for name, p in model.named_parameters() if p.requires_grad)
    visual_file = ROOT / "general_jepa/results/zero_drift_additive_potential_20261208/CROSSED_TRANSITION_ANT_PUBLISHED_VISUAL.json"
    archived_visual = json.loads(visual_file.read_text(encoding="utf-8"))["decision_rows"]
    visual_lookup = {(r["source"], r["history"], r["goal"]): r for r in archived_visual}
    trace["true_visual_score_conflicts"] = {"fit": "full crossed visual paths unavailable",
                                             "dev": []}
    for row in selected["dev"]:
        raw = visual_lookup[(row["source"], row["history"], row["goal_id"])]
        if raw["truth"] != row["goal_hit"].tolist():
            raise ValueError("The true geometric audit must use the same original outcome")
        scores = raw["scores"]["actual_tail"]
        winner = max(range(len(scores)), key=scores.__getitem__)
        trace["true_visual_score_conflicts"]["dev"].append(dict(
            source=row["source"], history=row["history"], selected=winner,
            selected_success=bool(raw["truth"][winner]), score=scores[winner]))
    def save():
        output.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")

    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with native_attention("ant"):
        if args.directional:
            trace["directional"] = directional_check(model, rows["fit"][0])
            save()
        if args.directional_only:
            trace["seconds"] = time.perf_counter() - started
            if device.type == "cuda":
                trace["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            save()
            return
        with torch.no_grad():
            trace["initial_eval"] = {}
            for split, group in rows.items():
                trace["initial_eval"][split] = []
                for row in group:
                    _, metrics = loss_and_metrics(model, row, activity_weight, checkpoint=False)
                    metrics.pop("initial_hidden")
                    trace["initial_eval"][split].append(dict(
                        source=row["source"], history=row["history"], **scalar_metrics(metrics)))
        save()
        for step in range(args.steps):
            # One menu per source, alternating the two predeclared histories.
            batch = [rows["fit"][source_index * 2 + step % 2] for source_index in range(4)]
            optimizer.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            batch_metrics = []
            for row_index, row in enumerate(batch):
                total, metrics = loss_and_metrics(model, row, activity_weight)
                if step == 0 and row_index == 0 and activity_weight:
                    activity_gradients = torch.autograd.grad(
                        metrics["activity"], params, retain_graph=True, allow_unused=True)
                    grounding_gradients = torch.autograd.grad(
                        metrics["grounding"], params, retain_graph=True, allow_unused=True)
                    initial_activity, = torch.autograd.grad(
                        metrics["activity"], metrics["initial_hidden"], retain_graph=True)
                    def grad_norm(values):
                        return float(torch.stack([v.square().sum() for v in values if v is not None]).sum().sqrt())
                    trace["first_gradient_components"] = dict(
                        scope="one first menu, before batch update",
                        activity_norm=grad_norm(activity_gradients), grounding_norm=grad_norm(grounding_gradients),
                        initial_hidden_activity_norm=float(initial_activity.norm()),
                        unused_activity=sum(v is None for v in activity_gradients),
                        unused_grounding=sum(v is None for v in grounding_gradients))
                metrics.pop("initial_hidden")
                (total / len(batch)).backward()
                batch_metrics.append(dict(source=row["source"], history=row["history"],
                                          total=float(total.detach()), **scalar_metrics(metrics)))
            nonfinite = [name for name, p in model.named_parameters()
                         if p.requires_grad and p.grad is not None and not p.grad.isfinite().all()]
            if nonfinite:
                raise FloatingPointError(f"Nonfinite gradients: {nonfinite}")
            missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
            if missing:
                raise RuntimeError(f"Missing gradients: {missing}")
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            trace["steps"].append(dict(step=step, menus=batch_metrics, grad_norm=float(norm),
                                       seconds=time.perf_counter()-t0,
                                       cuda_peak_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                                                  if device.type == "cuda" else None)))
            torch.save({name: value.detach().cpu() for name, value in model.named_parameters()
                        if value.requires_grad}, OUT / (args.arm + "_trainable.pt"))
            save()
        with torch.no_grad():
            for split, group in rows.items():
                trace["final_eval"][split] = []
                for row in group:
                    _, metrics = loss_and_metrics(model, row, activity_weight, checkpoint=False)
                    metrics.pop('initial_hidden')
                    trace["final_eval"][split].append(dict(source=row["source"], history=row["history"],
                                                           **scalar_metrics(metrics)))
                    save()
    trace["seconds"] = time.perf_counter() - started
    trace["cuda_peak_allocated_bytes"] = (torch.cuda.max_memory_allocated(device)
                                          if device.type == "cuda" else None)
    save()
    if not args.double:
        torch.save({name: value.detach().cpu() for name, value in model.named_parameters()
                    if value.requires_grad}, OUT / (args.arm + "_trainable.pt"))
    print(json.dumps({"arm": args.arm, "seconds": trace["seconds"],
                      "steps": len(trace["steps"]), "output": str(output)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("dual_task", "dual_physical", "event_task"), required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--packet", type=Path, default=PACKET)
    parser.add_argument("--directional", action="store_true")
    parser.add_argument("--double", action="store_true")
    parser.add_argument("--directional-only", action="store_true")
    args = parser.parse_args()
    if args.directional_only and not args.directional:
        parser.error("--directional-only requires --directional")
    run(args)


if __name__ == "__main__":
    main()
