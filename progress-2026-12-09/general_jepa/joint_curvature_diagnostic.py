"""Attribute one actual AntMaze transfer at an already trained joint checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from general_jepa.activity_completion import expected_activity_cost, visual_grounding_loss
from general_jepa.audit_joint_training import fit_menu
from general_jepa.native_revision_data import PRESSURE
from general_jepa.stateful_jepa import JointPredictiveDynamics
from general_jepa.train_native_revision import load_host, native_attention
from general_jepa.train_stateful_jepa import load_trainable, planner_cost


def squared_norm(value):
    return value.detach().double().square().sum().item()


def clamped_curvature(model, work, direction, anchor, action, goal, observed):
    """Compute one directional HVP with the actual receipt held fixed."""
    work = work.detach().requires_grad_(True)
    memory, physical = model.proposals(work, anchor, action, goal)
    energy = 0.5 * ((work - memory).square().sum() + (observed - physical).square().sum())
    gradient, = torch.autograd.grad(energy, work, create_graph=True)
    curvature, = torch.autograd.grad(gradient, work, grad_outputs=direction)
    step = model.step_size
    mapped_direction = direction - step * curvature
    input_power = squared_norm(direction)
    metrics = dict(input_l2=input_power ** 0.5, output_l2=squared_norm(mapped_direction) ** 0.5)
    if input_power:
        rayleigh = (direction.double() * curvature.double()).sum().item() / input_power
        curvature_power = squared_norm(curvature) / input_power
        gain_squared = squared_norm(mapped_direction) / input_power
        identity = 1 - 2 * step * rayleigh + step ** 2 * curvature_power
        metrics.update(rayleigh=rayleigh, curvature_power=curvature_power,
                       instantaneous_log_power_rate=-2 * rayleigh,
                       euler_quadratic_term=step ** 2 * curvature_power,
                       measured_gain_squared=gain_squared, identity_gain_squared=identity,
                       identity_absolute_error=abs(gain_squared - identity),
                       negative_rayleigh=rayleigh < 0,
                       quadratic_overcomes_contraction=rayleigh > 0 and gain_squared > 1,
                       positive_curvature_above_step_limit=rayleigh > 2 / step)
    return (work - step * gradient).detach(), mapped_direction.detach(), metrics


@torch.no_grad()
def trace_input(model, row):
    """Use the actual raw45 second write as the only probe direction."""
    history, actions, goal = row["history_latents"], row["history_actions"], row["goal"][None]
    if len(history) != 11 or len(actions) != 10 or row["candidate_actions"].shape[:2] != (8, 60):
        raise ValueError("Expected the previous AntMaze fit audit menu at raw50")
    state = model.initial(history[:1])
    for action, observed in zip(actions[:8], history[1:9], strict=True):
        state = model.advance_factual(state, action[None], goal, observed[None], goal)
    action, observed, anchor = actions[8:9], history[9:10], state[:, -1]
    u_minus, v_minus = model.prior(state, action, goal)
    first = model.clamped_step(u_minus, observed, anchor, action, goal)
    write = model.evidence_step(first, anchor, action, observed - v_minus)
    state = model.receive(u_minus, v_minus, anchor, action, goal, observed)
    return state, actions[9:10], goal, history[10:11], write


def measure(model, row, *, temperature, grounding_weight):
    state, action, goal, observed, direction = trace_input(model, row)
    input_norm = squared_norm(direction) ** 0.5
    if input_norm == 0:
        raise ValueError("The fixed raw45 evidence probe is zero; its directional gain is undefined")
    work, anchor = state[:, :-1], state[:, -1]

    def anchored(value):
        return torch.cat((value, anchor[:, None]), dim=1)

    def transfer(value):
        return model.advance_factual(anchored(value), action, goal, observed, goal)

    prior, free_tangent = torch.autograd.functional.jvp(
        lambda value: model.prior(anchored(value), action, goal), work, direction)
    next_work, tangent, first = clamped_curvature(model, prior[0], free_tangent[0], anchor, action, goal, observed)
    final_work, mapped, second = clamped_curvature(model, next_work, tangent, anchor, action, goal, observed)
    endpoint, full_tangent = torch.autograd.functional.jvp(transfer, work, direction)
    chain_difference = full_tangent[:, :-1] - mapped
    if not torch.equal(endpoint[:, -1], observed) or torch.count_nonzero(full_tangent[:, -1]):
        raise ValueError("Memory intervention changed the common real observation")

    endpoint = endpoint.detach().requires_grad_(True)
    future = model.rollout(endpoint, row["candidate_actions"][None], goal, checkpoint_forecast=True)
    scores = planner_cost("ant", future, goal)
    true_cost = (~row["goal_hit"])[None].float()
    activity = expected_activity_cost(scores, true_cost, torch.isfinite(true_cost),
                                      temperature=temperature).mean()
    actual = torch.cat((row["actual_first"][:, None], row["actual_later"]), dim=1)[None]
    is_observed = torch.nn.functional.pad(row["actual_later_mask"], (1, 0), value=True)[None]
    grounding = visual_grounding_loss(future, actual, is_observed).mean()
    activity_gradient, = torch.autograd.grad(activity, endpoint, retain_graph=True)
    grounding_gradient, = torch.autograd.grad(grounding, endpoint)
    activity_credit = (activity_gradient.detach().double() * full_tangent.double()).sum().item()
    grounding_credit = (grounding_gradient.detach().double() * full_tangent.double()).sum().item()
    output_norm = squared_norm(full_tangent[:, :-1]) ** 0.5
    activity_cotangent_norm = squared_norm(activity_gradient[:, :-1]) ** 0.5
    task_alignment_denominator = output_norm * activity_cotangent_norm
    return dict(source=int(row["source"]), history=int(row["history"]), goal_id=int(row["goal_id"]),
                probe="actual raw45 second evidence write", measured_transfer_raw=[45, 50],
                step_size=model.step_size, input_l2=input_norm,
                after_free_work_l2=squared_norm(free_tangent[0]) ** 0.5,
                after_free_sensor_l2=squared_norm(free_tangent[1]) ** 0.5,
                clamped_steps=[first, second], endpoint_work_l2=output_norm,
                transfer_work_gain=output_norm / input_norm,
                endpoint_sensor_l2=squared_norm(full_tangent[:, -1]) ** 0.5,
                chain_tangent_l2_error=squared_norm(chain_difference) ** 0.5,
                chain_primal_l2_error=squared_norm(endpoint[:, :-1] - final_work) ** 0.5,
                loss_scope="post-query objective conditional on endpoint; prefix grounding is not varied",
                forecast_checkpointed=True,
                conditional_task_loss=float(activity.detach()), conditional_future_grounding_loss=float(grounding.detach()),
                endpoint_task_memory_cotangent_l2=activity_cotangent_norm,
                endpoint_task_tangent_alignment=(activity_credit / task_alignment_denominator
                                                 if task_alignment_denominator else None),
                directional_task_loss_derivative=activity_credit,
                directional_future_grounding_loss_derivative=grounding_credit,
                directional_conditional_loss_derivative=activity_credit + grounding_weight * grounding_credit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=PRESSURE / "NATIVE_REVISION_ANT_DATA.pt")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--grounding-weight", type=float, default=.1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75)
    row = {name: value.to(args.device) if isinstance(value, torch.Tensor) else value
           for name, value in fit_menu(args.data).items()}
    model = JointPredictiveDynamics(load_host("ant", args.device), visual_dim=256).eval()
    load_trainable(model, args.checkpoint, "ant")
    model.requires_grad_(False)
    with native_attention("ant"):
        result = measure(model, row, temperature=args.temperature, grounding_weight=args.grounding_weight)
    result.update(checkpoint=str(args.checkpoint), device=args.device, temperature=args.temperature,
                  grounding_weight=args.grounding_weight)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
