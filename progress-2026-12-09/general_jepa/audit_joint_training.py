"""Audit actual activity gradients through one complete AntMaze fit menu."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from torch.utils.checkpoint import checkpoint

from general_jepa.activity_completion import expected_activity_cost, visual_grounding_loss
from general_jepa.native_revision_data import PRESSURE
from general_jepa.stateful_jepa import JointPredictiveDynamics
from general_jepa.train_native_revision import load_host, native_attention
from general_jepa.train_stateful_jepa import planner_cost


TEMPERATURE = 1.
GROUNDING_WEIGHT = .1
RECEIPTS = (5, 25, 50)
PRIVATE_STEPS = (55, 200, 350)


class TracedJointDynamics(JointPredictiveDynamics):
    """Observe exact outputs of the production Euler steps."""

    capture = None

    def _energy_step(self, u, boundary, anchor, action, goal):
        output = super()._energy_step(u, boundary, anchor, action, goal)
        if self.capture is not None:
            self.capture.append(output)
        return output


def fit_menu(data):
    packet = torch.load(data, weights_only=True, map_location="cpu", mmap=True)
    if packet["task"] != "ant" or packet["meta"]["history_size"] != 1:
        raise ValueError("Expected the released AntMaze crossed raw50 fit protocol")
    fit = set(packet["meta"]["sources"]["fit"])
    if fit.intersection(packet["meta"]["sources"]["dev"]):
        raise ValueError("The AntMaze fit and developer sources must be disjoint")
    eligible = []
    for row in packet["fit"]:
        if row["source"] not in fit:
            raise ValueError("A training row is absent from the fit source manifest")
        if row["goal_id"] == row["source"] and not row["goal_settled"]:
            hit = row["goal_hit"]
            if hit.dtype != torch.bool:
                raise ValueError("Activity outcomes must be observed binary success flags")
            if bool(hit.any() and (~hit).any()):
                eligible.append(row)
    if not eligible:
        raise ValueError("No mixed original-goal menu exists on fit sources")
    return min(eligible, key=lambda row: (row["source"], row["history"], row["goal_id"]))


def trace_forward(model, row, *, recompute):
    history = row["history_latents"]
    issued = row["history_actions"]
    actions = row["candidate_actions"]
    goal = row["goal"][None]
    if (len(history) != 11 or len(issued) != 10 or actions.shape[:2] != (8, 60)
            or row["goal_hit"].shape != (8,) or row["actual_later_mask"].shape != (8, 59)):
        raise ValueError("Expected the complete raw0–50 factual prefix and eight 60-block true continuations")
    state = model.initial(history[:1])
    traces = {}
    transfer = None
    for raw, command, observation in zip(range(5, 51, 5), issued, history[1:], strict=True):
        anchor, command, observation = state[:, -1], command[None], observation[None]
        model.capture = [] if raw in RECEIPTS else None
        try:
            u_minus, v_minus = model.prior(state, command, goal)
            state = model.receive(u_minus, v_minus, anchor, command, goal, observation)
            steps = model.capture
        finally:
            model.capture = None
        if steps is not None:
            for index, (u, v) in enumerate(steps, 1):
                phase = f"free{index}" if index <= 2 else f"clamped{index - 2}"
                traces[f"raw{raw}_{phase}_work"] = u
                if index <= 2:
                    traces[f"raw{raw}_{phase}_sensors"] = v
            traces[f"raw{raw}_actual_commit"] = state
            if raw == RECEIPTS[0]:
                transfer = (u_minus, anchor, command, observation - v_minus)
    private = state.repeat_interleave(len(actions), dim=0)
    candidate_goal = goal.repeat_interleave(len(actions), dim=0)
    future = []
    for raw, command in zip(range(55, 351, 5), actions.unbind(1), strict=True):
        if recompute:
            private = checkpoint(model.unfold, private, command, candidate_goal,
                                 use_reentrant=False, preserve_rng_state=False)
        else:
            private = model.unfold(private, command, candidate_goal)
        future.append(private[:, -1])
        if raw in PRIVATE_STEPS:
            traces[f"raw{raw}_private_state"] = private
    return torch.stack(future, dim=1)[None], traces, transfer


def gradient_reading(gradient):
    if gradient is None:
        return dict(connected=False, l2=0., rms=0.)
    norm = float(gradient.detach().double().norm())
    return dict(connected=True, l2=norm, rms=norm / gradient.numel() ** .5)


def local_transfer(model, transfer, cotangent):
    work, anchor, action, innovation = (tensor.detach() for tensor in transfer)
    if cotangent is None:
        raise RuntimeError("The first clamped work state is outside the activity graph")
    lam = cotangent.detach()
    with torch.no_grad():
        write = model.evidence_step(work, anchor, action, innovation)
    _, physical_jvp = torch.autograd.functional.jvp(lambda x: model.physical(x, anchor, action), work, lam)
    left = float(model.step_size * (physical_jvp.double() * innovation.double()).sum())
    right = float((lam.double() * write.double()).sum())
    error = abs(left - right)
    return dict(raw=RECEIPTS[0], evaluate_at="u_minus", cotangent_of="first clamped work state",
                fixed_innovation_l2=float(innovation.double().norm()), activity_cotangent_l2=float(lam.double().norm()),
                jvp_product=left, vjp_product=right, absolute_error=error,
                relative_error=error / max(abs(left), abs(right), 1e-30))


def audit(model, row, *, recompute=False):
    predicted, traces, transfer = trace_forward(model, row, recompute=recompute)
    goal = row["goal"][None]
    target_cost = (~row["goal_hit"])[None].float()
    valid = torch.ones_like(target_cost, dtype=torch.bool)
    scores = planner_cost("ant", predicted, goal)
    actual = torch.cat((row["actual_first"][:, None], row["actual_later"]), dim=1)[None]
    observed = torch.nn.functional.pad(row["actual_later_mask"], (1, 0), value=True)[None]
    activity = expected_activity_cost(scores, target_cost, valid, temperature=TEMPERATURE).mean()
    grounding = visual_grounding_loss(predicted, actual, observed).mean()
    combined = activity + GROUNDING_WEIGHT * grounding
    if not bool(torch.isfinite(combined)):
        raise FloatingPointError("Nonfinite complete native activity objective")
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    nodes = (scores, *traces.values(), *params.values())
    activity_gradient = torch.autograd.grad(activity, nodes, retain_graph=True, allow_unused=True)
    combined_gradient = torch.autograd.grad(combined, nodes, allow_unused=True)
    with torch.no_grad():
        probability = (-scores.detach() / TEMPERATURE).softmax(-1)
        analytic_score_gradient = probability * (activity.detach() - target_cost) / TEMPERATURE
        score_error = float((activity_gradient[0] - analytic_score_gradient).abs().max())
        temporal_argmin = (predicted[..., :goal.shape[-1]] - goal[:, None, None]).square().mean(-1).argmin(-1)
    raw5_lambda = activity_gradient[1 + list(traces).index("raw5_clamped1_work")]
    names = ("native_scores", *traces, *params)
    return dict(source=int(row["source"]), history=int(row["history"]), goal_id=int(row["goal_id"]),
                factual_blocks=10, candidates=8, candidate_blocks=60, observed_target_blocks=int(observed.sum()),
                raw_query=50, raw_deadline=350, optimizer_steps=0,
                temperature=TEMPERATURE, grounding_weight=GROUNDING_WEIGHT, step_size=model.step_size,
                true_cost=target_cost[0].tolist(), native_scores=scores.detach()[0].tolist(),
                native_score_block_end_raw=(55 + 5 * temporal_argmin[0]).tolist(),
                activity=float(activity.detach()), grounding=float(grounding.detach()), combined=float(combined.detach()),
                score_gradient_max_abs_error=score_error,
                local_transfer=local_transfer(model, transfer, raw5_lambda),
                gradient={name: dict(activity=gradient_reading(first), combined=gradient_reading(second))
                          for name, first, second in zip(names, activity_gradient, combined_gradient, strict=True)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PRESSURE / "NATIVE_REVISION_ANT_DATA.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-forecast", action="store_true", help="Recompute native forecast activations")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75, device.index)
        torch.cuda.reset_peak_memory_stats(device)
    selected = fit_menu(args.data)
    row = {name: value.to(device) if isinstance(value, torch.Tensor) else value for name, value in selected.items()}
    print(json.dumps({name: row[name] for name in ("source", "history", "goal_id")}), flush=True)
    start = time.perf_counter()
    model = TracedJointDynamics(load_host("ant", device), visual_dim=256).eval()
    with native_attention("ant"):
        result = audit(model, row, recompute=args.checkpoint_forecast)
    result.update(device=str(device), dtype=str(row["history_latents"].dtype), seed=0,
                  forecast_checkpointed=args.checkpoint_forecast, seconds=time.perf_counter()-start,
                  cuda_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
