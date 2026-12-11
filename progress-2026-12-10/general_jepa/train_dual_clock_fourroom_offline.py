"""FourRoom logged-policy one-decision intervention on real complete activities.

The behavior root distribution and post-decision continuation remain the
archived policy. This objective is not an on-policy full-activity gradient.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from general_jepa.fourroom_full_activity import candidate_scores, mixed_probabilities
from general_jepa.stateful_jepa import DualClockJEPA
from general_jepa.train_standard_ant_activity import load_training_host

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "general_jepa/results/fourroom_full_activity_20261210/incremental_task_early/round_1/episodes"
OUT = ROOT / "general_jepa/results/dual_clock_20261210"


def archive(packet_path=None):
    if packet_path is not None:
        view = torch.load(packet_path, weights_only=True, map_location="cpu")
        if view.get("schema") != "fourroom_raw110_training_view_v1":
            raise ValueError("Expected the labeled FourRoom raw110 training view")
        packets = {(p["source"], p["repeat"]): p for p in view["episodes"]}
        if set(packets) != {(source, repeat) for source in (7, 11) for repeat in range(4)}:
            raise ValueError("The training view must contain exactly the eight fixed roots")
    else:
        packets = None
    result = []
    for source in (7, 11):
        group = []
        for repeat in range(4):
            path = ARCHIVE / f"source{source:02d}_repeat{repeat}.pt"
            packet = (torch.load(path, weights_only=True, map_location="cpu")
                      if packets is None else packets[source, repeat])
            episode = packet["episode"]
            if (packet["source"], packet["repeat"]) != (source, repeat):
                raise ValueError("Archive source/repeat does not match frozen protocol")
            if (episode["source"], episode["repeat"]) != (source, repeat):
                raise ValueError("Episode source/repeat differs from its packet")
            if episode["sampling_seed"] != packet["sampling_seed"]:
                raise ValueError("Episode and packet sampling seeds differ")
            if float(episode["cost"]) != float(not episode["success"]):
                raise ValueError("Activity cost must be the recorded original terminal result")
            decisions = [d for d in episode["decisions"] if d["raw_start"] == 110]
            if len(decisions) != 1 or decisions[0]["block_index"] != 22:
                raise ValueError("Expected the predeclared raw110 decision after 22 real blocks")
            decision = decisions[0]
            if len(episode["blocks"]) < 22 or any(block["observed"] is None for block in episode["blocks"][:22]):
                raise ValueError("The raw110 training view must contain all 22 actual complete prefix blocks")
            candidates = decision["candidates"]
            indices = decision["probe_indices"]
            if (candidates.shape != (8, 11, 10) or decision["probabilities"].shape != (8,)
                    or decision["probe_observations"].shape != (len(indices), 11, 192)
                    or not all(bool(t.isfinite().all()) for t in
                               (candidates, decision["probabilities"], decision["probe_observations"]))
                    or not bool((decision["probabilities"] > 0).all())
                    or abs(float(decision["probabilities"].sum()) - 1.) > 1e-5
                    or not 0 <= int(decision["selected_index"]) < 8
                    or not 0 <= int(decision["native_index"]) < 8
                    or any(not 0 <= int(i) < 8 for i in indices)):
                raise ValueError("Recorded actions, behavior propensities or actual probes are invalid")
            group.append((episode, decisions[0]))
        if len({ep["sampling_seed"] for ep, _ in group}) != 4:
            raise ValueError("Leave-one-out baseline requires four distinct sampling seeds")
        for episode, decision in group:
            baseline = sum(float(other["cost"]) for other, _ in group if other is not episode) / 3
            result.append((episode, decision, baseline))
    return result


def objective(model, episode, decision, baseline, activity_weight, device, checkpoint=True):
    goal = episode["goal"][None].to(device)
    anchor = episode["initial_anchor"][None].to(device)
    state = model.initial(anchor, goal)
    initial_hidden = state.hidden
    factual_errors = []
    for block in episode["blocks"][:decision["block_index"]]:
        if block["observed"] is None:
            raise ValueError("The prefix must consist of actual complete observation blocks")
        action = block["action"][None].to(device)
        target = block["observed"][None].to(device)
        pending = model.prior(state, action, goal)
        factual_errors.append((pending.prediction - target).square().mean())
        state = model.receive(pending, target)
    candidates = decision["candidates"].to(device)
    predictions = model.rollout(state, candidates[None], goal, checkpoint_forecast=checkpoint)[0]
    scores = (predictions[:, -2:] - goal.detach()).square().sum((-1, -2))
    pi = mixed_probabilities(scores, int(decision["native_index"]), float(decision["temperature"]))
    selected = int(decision["selected_index"])
    behavior = float(decision["probabilities"][selected])
    if not 0 < behavior <= 1:
        raise ValueError("Recorded behavior propensity must have full support")
    target_index = decision["probe_indices"].to(device)
    target = decision["probe_observations"].to(device)
    probe_errors = (predictions.index_select(0, target_index) - target).square().mean(-1)
    grounding = (torch.stack(factual_errors).sum() + probe_errors.sum()) / (len(factual_errors) + probe_errors.numel())
    advantage = float(episode["cost"]) - baseline
    activity = advantage * pi[selected] / behavior
    return activity_weight * activity + 0.1 * grounding, dict(
        source=episode["source"], repeat=episode["repeat"], cost=float(episode["cost"]),
        baseline=baseline, advantage=advantage, selected=selected, behavior=behavior,
        target_probability=float(pi[selected].detach()), ratio=float((pi[selected] / behavior).detach()),
        activity=float(activity.detach()), grounding=float(grounding.detach()),
        observed_prefix=len(factual_errors), observed_probe=int(probe_errors.numel()),
        ticks=state.ticks, candidate_scores=scores.detach().cpu().tolist()), (activity, grounding, initial_hidden)


def run(args):
    torch.manual_seed(0)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    group = archive(args.packet)
    host = load_training_host("fourroom", str(device))
    model = DualClockJEPA(host, visual_dim=192,
                          mechanism="event" if args.arm == "event_task" else "dual").to(device).eval()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-4)
    activity_weight = 0. if args.arm == "dual_physical" else 1.
    out = OUT / f"fourroom_{args.arm}"
    output = out.with_suffix(".json")
    trace = dict(arm=args.arm, protocol="FOURROOM_OFFLINE_PROTOCOL.md",
                 intended_estimate="behavior-root one-decision intervention, then original behavior continuation",
                 on_policy_full_activity=False, steps=[], evaluation={}, seed=0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    def save():
        output.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    start = time.perf_counter()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        rows = []
        for episode, decision, baseline in group:
            loss, details, components = objective(model, episode, decision, baseline, activity_weight, device)
            if step == 0 and not rows and activity_weight:
                activity, grounding, initial = components
                ga = torch.autograd.grad(activity, parameters, retain_graph=True, allow_unused=True)
                gp = torch.autograd.grad(grounding, parameters, retain_graph=True, allow_unused=True)
                gi, = torch.autograd.grad(activity, initial, retain_graph=True)
                def grad_norm(values):
                    return float(torch.stack([v.square().sum() for v in values if v is not None]).sum().sqrt())
                trace["first_gradient_components"] = dict(
                    source=episode["source"], repeat=episode["repeat"],
                    activity_norm=grad_norm(ga), grounding_norm=grad_norm(gp),
                    initial_hidden_activity_norm=float(gi.norm()),
                    unused_activity=sum(v is None for v in ga),
                    unused_grounding=sum(v is None for v in gp))
            (loss / len(group)).backward()
            rows.append(details)
        for name, p in model.named_parameters():
            if p.requires_grad and (p.grad is None or not bool(p.grad.isfinite().all())):
                raise FloatingPointError(f"Missing or nonfinite gradient in {name}")
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True))
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        trace["steps"].append(dict(step=step, grad_norm=norm, menus=rows,
                                   seconds=time.perf_counter()-started,
                                   cuda_peak_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                                              if device.type == "cuda" else None)))
        torch.save(dict(task="fourroom", mechanism=model.mechanism,
                        parameters={n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}),
                   OUT / f"fourroom_{args.arm}_checkpoint.pt")
        save()
    with torch.no_grad():
        for episode, decision, baseline in group:
            _, details, _ = objective(model, episode, decision, baseline, activity_weight, device, checkpoint=False)
            trace["evaluation"][f"{episode['source']}/{episode['repeat']}"] = details
    trace["seconds"] = time.perf_counter() - start
    save()
    print(json.dumps({"arm": args.arm, "seconds": trace["seconds"], "updates": len(trace["steps"])}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("dual_task", "dual_physical", "event_task"), required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--packet", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
