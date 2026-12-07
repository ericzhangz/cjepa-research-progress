"""Exact CPU contracts for both official frozen hosts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .analyze_stage0 import load_records
from .lewm_rollout import _native_module
from .tension_flow import TensionJEPA


def exact_difference(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.shape != right.shape:
        raise AssertionError(f"Shape mismatch in the native smoke check: {left.shape} vs {right.shape}")
    return float((left - right).abs().max())


def inputs_from_records(host, path: Path):
    rgb, commands, frame_valid, goals, replay, ids = load_records(path)
    eligible = np.flatnonzero(frame_valid.all(axis=(1, 2, 3)) & replay.all(axis=1))
    if not len(eligible):
        raise ValueError("Need one replay-verified source with a complete captured path")
    pick = int(eligible[0])
    frames = rgb[pick, :, 0, :5].reshape(-1, *rgb.shape[-3:])
    exposed = host.encode_rgb(frames).reshape(2, 5, host.latent_dim)
    actions = host.pack_actions(commands[pick, :, 0, :4])
    candidates = host.pack_actions(commands[pick, :, :, 4:])
    goal = host.encode_rgb(goals[pick:pick + 1]).expand(2, -1)
    return exposed, actions, candidates, goal, ids[pick].item()


@torch.no_grad()
def smoke(task: str, records: Path | None = None) -> dict:
    torch.manual_seed(0)
    host = _native_module("gile_lewm").make_host(task, "cpu")
    model = TensionJEPA(host, torch.ones(host.latent_dim)).eval()
    context_type = _native_module("lewm_context").LatentContext
    if records is None:
        exposed = torch.randn(2, 5, host.latent_dim) * 0.1
        actions = torch.randn(2, 4, host.action_dim) * 0.1
        candidates = torch.randn(2, 2, 2, host.action_dim) * 0.1
        goal = torch.randn(2, host.latent_dim) * 0.1
        source = None
        alternative_goal = goal.flip(0)
    else:
        exposed, actions, candidates, goal, source = inputs_from_records(host, records)
        alternative_goal = exposed[:, 0]
    if torch.equal(goal, alternative_goal):
        raise ValueError("The native invariance probe must actually change the goal")
    zero = model.initial_work(goal)
    context = context_type.start(exposed[:, 0], host.history_length)
    context = context.commit(actions[:, 0], exposed[:, 1]).commit(actions[:, 1], exposed[:, 2])
    alternative_context = context
    work, alternate_work = zero, torch.ones_like(zero)
    differences = {}
    for step in (2, 3):
        event = model.prepare(context, work, actions[:, step], goal)
        alternative = model.prepare(alternative_context, alternate_work, actions[:, step],
                                    alternative_goal)
        result = model.receive(event, exposed[:, step + 1])
        alternative_result = model.receive(alternative, exposed[:, step + 1])
        work, context = result.work, result.context
        alternate_work, alternative_context = alternative_result.work, alternative_result.context
        differences[f"prior_after_goal_work_change_{step - 1}"] = exact_difference(event.prior,
                                                                                  alternative.prior)
        differences[f"context_after_goal_work_change_{step - 1}"] = exact_difference(
            context.states, alternative_context.states)
        differences[f"actions_after_goal_work_change_{step - 1}"] = exact_difference(
            context.actions, alternative_context.actions)
    saved_work, saved_states, saved_actions = work.clone(), context.states.clone(), context.actions.clone()
    original = model.forecast(context, work, candidates, goal)
    reversed_order = model.forecast(context, work, candidates.flip(1), goal)
    no_work = model.forecast(context, zero, candidates, goal)
    differences["public_work_after_candidate_order_change"] = exact_difference(work, saved_work)
    differences["public_states_after_candidate_order_change"] = exact_difference(context.states, saved_states)
    differences["public_actions_after_candidate_order_change"] = exact_difference(context.actions, saved_actions)
    differences["physical_under_candidate_permutation"] = exact_difference(
        original.physical, reversed_order.physical.flip(1))
    differences["zero_work_prediction_vs_native"] = exact_difference(no_work.modulated, no_work.physical)
    differences["zero_work_modulated_cost_vs_native"] = exact_difference(no_work.modulated_cost,
                                                                          no_work.native_cost)
    differences["zero_work_star_cost_vs_native"] = exact_difference(no_work.star_cost, no_work.native_cost)
    return {"task": task, "records": str(records) if records else None,
            "source_id": source, "pass": all(value == 0.0 for value in differences.values()),
            "max_abs_differences": differences}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results" /
                        "stage01_contracts" / "native_smoke.json")
    parser.add_argument("--pusht-records", type=Path)
    parser.add_argument("--tworoom-records", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if (args.pusht_records is None) != (args.tworoom_records is None):
        parser.error("Supply both tasks' real records for a paired real-input smoke")
    hosts = [smoke("pusht", args.pusht_records), smoke("tworoom", args.tworoom_records)]
    report = {"device": "cpu",
              "input": "captured_rgb" if args.pusht_records else "synthetic_latents", "training": False,
              "environment_interactions": 0, "pytorch": torch.__version__, "hosts": hosts}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all(host["pass"] for host in hosts):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
