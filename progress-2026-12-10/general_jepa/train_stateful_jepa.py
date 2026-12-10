"""Fit the single-state LeWM on archived same-root, actually executed branches."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from itertools import zip_longest
import json
import math
from pathlib import Path
import random
import time

import torch

from general_jepa.activity_completion import expected_activity_cost, visual_grounding_loss
from general_jepa.lewm_rollout import _native_module
from general_jepa.native_revision_data import PRESSURE, load_revision_data
from general_jepa.stateful_jepa import JointPredictiveDynamics, StatefulJEPA
from general_jepa.train_native_revision import load_host, native_attention


def ant_fit_rows():
    packet = load_revision_data(PRESSURE / "NATIVE_REVISION_ANT_DATA.pt")
    for row in packet["fit"]:
        hit = row["goal_hit"]
        if row["goal_settled"] or not bool(hit.any() and (~hit).any()):
            continue
        later = row["actual_later"]
        yield dict(source=row["source"], anchor_raw=50, menu=row["history"], goal_id=row["goal_id"],
                   history_latents=row["history_latents"], history_actions=row["history_actions"],
                   candidate_actions=row["candidate_actions"], goal=row["goal"], cost=(~hit).float(),
                   actual=torch.cat((row["actual_first"][:, None], later), dim=1),
                   observed=torch.nn.functional.pad(row["actual_later_mask"], (1, 0), value=True))


def planner_cost(task, predicted, goal):
    distance = (predicted[..., :goal.shape[-1]] - goal[:, None, None]).square().mean(-1)
    if task == "ant":
        return distance.amin(-1)
    if task == "fourroom":
        return distance[..., -2:].mean(-1)
    if task == "pusht":
        return distance[..., -1]
    raise ValueError(f"Unknown native score for {task}")


def factual_state(model, row, *, receipt_goal=None):
    goal = row["goal"][None]
    received_goal = goal if receipt_goal is None else receipt_goal[None]
    history = row["history_latents"]
    state = model.initial(history[:1])
    for action, observation in zip(row["history_actions"], history[1:], strict=True):
        state = model.advance_factual(state, action[None], goal, observation[None], received_goal)
    return state


def joint_factual_prefix(model, row, *, diagnostics=False):
    history = row["history_latents"]
    goal = row["goal"][None]
    state = model.initial(history[:1])
    predictions, states, gap_rms = [], [], []
    for action, observation in zip(row["history_actions"], history[1:], strict=True):
        anchor, action = state[:, -1], action[None]
        u, v = model.prior(state, action, goal)
        predictions.append(v)
        if diagnostics:
            with torch.no_grad():
                gap = v - model.physical(u, anchor, action)
                gap_rms.append(gap.square().mean().sqrt())
        state = model.receive(u, v, anchor, action, goal, observation[None])
        states.append(state)
    return state, torch.cat(predictions), states, gap_rms


def objective(model, task, row, *, temperature, grounding_weight, root=None, return_details=False,
              checkpoint_forecast=False):
    goal = row["goal"][None]
    joint = isinstance(model, JointPredictiveDynamics)
    if joint:
        if root is not None:
            raise ValueError("Joint training requires predictions from the full factual prefix")
        state, factual, states, gap_rms = joint_factual_prefix(model, row, diagnostics=return_details)
    else:
        state = factual_state(model, row) if root is None else root
    branches = row["candidate_actions"][None]
    predicted = model.rollout(state, branches, goal, checkpoint_forecast=checkpoint_forecast)
    cost = row["cost"][None]
    scores = planner_cost(task, predicted, goal)
    activity = expected_activity_cost(scores, cost, torch.isfinite(cost), temperature=temperature).mean()
    observed = row["observed"]
    candidate_grounding = visual_grounding_loss(predicted, row["actual"][None], observed[None]).mean()
    grounding = candidate_grounding
    details = None
    if joint:
        prefix_blocks, candidate_blocks = len(factual), int(observed.sum())
        prefix_grounding = (factual - row["history_latents"][1:].detach()).square().mean()
        grounding = (prefix_blocks * prefix_grounding + candidate_blocks * candidate_grounding) / (
            prefix_blocks + candidate_blocks)
        if return_details:
            with torch.no_grad():
                work = torch.cat([x[:, :-1] for x in states])
                current_u = state[:, :-1].expand(branches.shape[1], -1, -1)
                anchor = state[:, -1].expand(branches.shape[1], -1)
                physical = model.physical(current_u, anchor, branches[0, :, 0])
                def centered(x):
                    return x - x.mean(dim=0, keepdim=True)

                first_truth, first_mask = row["actual"][:, 0], observed[:, 0]
                response_error = None
                if bool(first_mask.any()):
                    response_error = centered(physical[first_mask] - first_truth[first_mask]).square().mean().item()
                details = dict(prefix_grounding=prefix_grounding, candidate_grounding=candidate_grounding,
                               prefix_blocks=prefix_blocks, candidate_blocks=candidate_blocks,
                               prefix_gap_rms=torch.stack(gap_rms), prefix_work_rms=work.square().mean((1, 2)).sqrt(),
                               prefix_states=states, physical_relative_rms=centered(physical).square().mean().sqrt().item(),
                               physical_relative_error_mse=response_error)
    total = activity + grounding_weight * grounding
    if return_details:
        return total, activity, grounding, scores, details
    return total, activity, grounding, scores


def gradient_norm(gradients):
    squared = [g.detach().float().square().sum() for g in gradients if g is not None]
    return torch.stack(squared).sum().sqrt().item() if squared else 0.0


def _clip_gradients(model, max_norm):
    if not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("The global gradient norm limit must be finite and positive")
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    for name, parameter in trainable:
        if parameter.grad is None:
            raise RuntimeError(f"Missing gradient for trainable parameter {name}")
        if not bool(parameter.grad.isfinite().all()):
            raise FloatingPointError(f"Nonfinite gradient in trainable parameter {name}")
    return float(torch.nn.utils.clip_grad_norm_([p for _, p in trainable], max_norm, error_if_nonfinite=True))


def _fit_schedule(by_source, steps, *, complete_pass):
    rng = random.Random(0)
    sources = sorted(by_source)
    if not complete_pass:
        return [rng.choice(by_source[rng.choice(sources)]) for _ in range(steps)]
    queues = [rng.sample(by_source[source], len(by_source[source])) for source in sources]
    return [row for cycle in zip_longest(*queues) for row in cycle if row is not None]


def _fit_probes(model, task, rows, device, temperature, grounding_weight):
    results = []
    with torch.no_grad():
        for row in rows:
            row = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in row.items()}
            loss, activity, grounding, scores, details = objective(
                model, task, row, temperature=temperature, grounding_weight=grounding_weight, return_details=True)
            picked = int(scores[0].argmin())
            results.append(dict(source=row["source"], menu=row["menu"], goal_id=row["goal_id"],
                                loss=loss.item(), activity=activity.item(), grounding=grounding.item(),
                                prefix_grounding=details["prefix_grounding"].item(),
                                candidate_grounding=details["candidate_grounding"].item(),
                                physical_relative_error_mse=details["physical_relative_error_mse"],
                                prefix_gap_rms=details["prefix_gap_rms"].tolist(),
                                actual_cost=float(row["cost"][picked])))
    return results


def load_trainable(model, path, task):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact.get("mechanism", "stateful_token") != model.mechanism:
        raise ValueError("Checkpoint was trained with a different state evolution law")
    if (artifact["task"], artifact["visual_dim"], artifact["memory_tokens"]) != (
            task, model.visual_dim, model.memory_tokens):
        raise ValueError("Checkpoint uses a different released host or token state")
    target = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    parameters = artifact["parameters"]
    if target.keys() != parameters.keys():
        raise ValueError("Checkpoint does not contain the same set of trainable tensors")
    with torch.no_grad():
        for name, parameter in target.items():
            value = parameters[name]
            if value.shape != parameter.shape:
                raise ValueError(f"Incompatible trainable tensor {name}")
            parameter.copy_(value)


@torch.no_grad()
def intervention_evaluation(model, rows, task, device):
    """Compare the token model with the released host on identical real candidates."""
    model.eval()
    context_type = _native_module("lewm_context").LatentContext
    results = []
    for row in rows:
        row = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in row.items()}
        history, goal = row["history_latents"], row["goal"][None]
        candidates = row["candidate_actions"]
        history_size = model.host.history_length if task == "pusht" else 1
        context = context_type.start(history[:1], history_size)
        for command, observation in zip(row["history_actions"], history[1:], strict=True):
            context = context.commit(command[None], observation[None])
        # All LoRA up matrices are zeroed only for the native baseline call.
        lora = [(block.attn.to_qkv, block.adaLN_modulation[-1]) for block in model.native.transformer.layers]
        adapters = [adapter for pair in lora for adapter in pair]
        updates = [adapter.up.clone() for adapter in adapters]
        for adapter in adapters:
            adapter.up.zero_()
        try:
            native = context.repeat_interleave(len(candidates)).rollout(candidates, model.host.predict)[None]
        finally:
            for adapter, weights in zip(adapters, updates, strict=True):
                adapter.up.copy_(weights)
        state = factual_state(model, row)
        predicted = model.rollout(state, candidates[None], goal)
        prior_cost = planner_cost(task, native, goal)[0]
        new_cost = planner_cost(task, predicted, goal)[0]
        truth = row["cost"]
        released_pick, student_pick = int(prior_cost.argmin()), int(new_cost.argmin())
        results.append(dict(source=row["source"], condition=row["condition"], anchor_raw=row["anchor_raw"],
                            outcomes=truth.tolist(), released=prior_cost.tolist(), stateful=new_cost.tolist(),
                            released_pick=released_pick, stateful_pick=student_pick,
                            released_actual_cost=float(truth[released_pick]), stateful_actual_cost=float(truth[student_pick])))
    summary = {}
    for cond in sorted({row["condition"] for row in results}):
        panel = [row for row in results if row["condition"] == cond]
        summary[cond] = dict(menus=len(panel), mixed=sum(len(set(row["outcomes"])) > 1 for row in panel),
                             released_hits=sum(row["released_actual_cost"] == 0 for row in panel),
                             stateful_hits=sum(row["stateful_actual_cost"] == 0 for row in panel),
                             changed_picks=sum(row["released_pick"] != row["stateful_pick"] for row in panel))
    return dict(summary=summary, rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("pusht", "fourroom", "ant"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--complete-fit-pass", action="store_true",
                        help="visit each eligible Ant fit menu once, interleaved by source")
    parser.add_argument("--progress", type=Path, help="write each completed training step to JSONL")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--grounding-weight", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--memory-tokens", type=int, default=2)
    parser.add_argument("--joint", action="store_true", help="fit the AntMaze joint predictive dynamics")
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--checkpoint-forecast", action="store_true",
                        help="use non-reentrant checkpointing through candidate transitions")
    parser.add_argument("--warm-start", type=Path, help="load compatible trainable tensors after nominal distillation")
    parser.add_argument("--intervention-root", type=Path, help="replayed real same-root menus for PushT or FourRoom")
    parser.add_argument("--evaluate-heldout", action="store_true", help="score captured heldout same-root menus without fitting")
    parser.add_argument("--checkpoint", type=Path, help="save trained tensors for the same released host")
    args = parser.parse_args()
    if args.joint and (args.task != "ant" or args.memory_tokens != 2):
        parser.error("The joint training route uses the audited two-slot AntMaze model")
    if args.complete_fit_pass and (not args.joint or args.steps is not None):
        parser.error("Use --complete-fit-pass only for the joint route and without --steps")
    if args.evaluate_heldout and args.intervention_root is None:
        parser.error("Heldout evaluation requires a captured intervention archive")
    requires_steps = not (args.evaluate_heldout or args.complete_fit_pass)
    if (requires_steps and (args.steps is None or args.steps < 1)) or args.grounding_weight <= 0 or args.lr <= 0:
        parser.error("Steps, grounding weight and learning rate must be positive")
    if not math.isfinite(args.clip_norm) or args.clip_norm <= 0:
        parser.error("The global gradient norm limit must be finite and positive")
    for path in (args.output, args.progress, args.checkpoint):
        if path is not None and path.exists():
            raise FileExistsError(path)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75)

    if args.task == "ant":
        if args.intervention_root is not None:
            parser.error("AntMaze already uses the published fit archive; use its crossed evaluation CLI")
        host = load_host("ant", args.device)
        samples = ant_fit_rows()
    else:
        from general_jepa.stateful_branch_data import archived_rows, fourroom_intervention_rows, pusht_intervention_rows

        host = _native_module("gile_lewm").make_host(args.task, args.device)
        if args.intervention_root is None:
            samples = archived_rows(args.task, host)
        else:
            split = "heldout" if args.evaluate_heldout else "fit"
            reader = pusht_intervention_rows if args.task == "pusht" else fourroom_intervention_rows
            samples = reader(args.intervention_root, host, split)
    if args.joint:
        model = JointPredictiveDynamics(host, visual_dim=256).train()
    else:
        model = StatefulJEPA(host, visual_dim=256 if args.task == "ant" else host.latent_dim,
                             memory_tokens=args.memory_tokens).train()
    if args.warm_start is not None:
        load_trainable(model, args.warm_start, args.task)
    if args.evaluate_heldout:
        result = intervention_evaluation(model, samples, args.task, args.device)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        print(json.dumps(result["summary"], indent=2), flush=True)
        return
    trainable = [p for p in model.parameters() if p.requires_grad]
    lora = [p for p in model.host.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    by_source = defaultdict(list)
    for row in samples:
        if not row.get("prefix_hit", False):
            by_source[row["source"]].append(row)
    if not any(row["cost"].min() != row["cost"].max() for rows in by_source.values() for row in rows):
        raise ValueError("Fit archive has no real same-root contrast in activity outcomes")
    sources = sorted(by_source)
    schedule = _fit_schedule(by_source, args.steps, complete_pass=args.complete_fit_pass)
    records = []
    probes = [min(by_source[source], key=lambda row: (row["goal_id"] != source, row["menu"], row["goal_id"]))
              for source in sources] if args.joint else []
    started = time.perf_counter()
    logger = args.progress.open("x", encoding="utf-8", buffering=1) if args.progress else nullcontext()
    with native_attention(args.task), logger as log:
        before = _fit_probes(model, args.task, probes, args.device, args.temperature, args.grounding_weight)
        for step, row in enumerate(schedule, 1):
            row = {key: value.to(args.device) if isinstance(value, torch.Tensor) else value
                   for key, value in row.items()}
            optimizer.zero_grad(set_to_none=True)
            root = None if args.joint else factual_state(model, row)
            loss, activity, grounding, scores, details = objective(
                model, args.task, row, temperature=args.temperature, grounding_weight=args.grounding_weight,
                root=root, return_details=True, checkpoint_forecast=args.checkpoint_forecast)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite objective on fit step {step}")
            receipt = 0.0
            propagation = None
            if args.joint and (step == 1 or step % 24 == 0 or step == len(schedule)):
                states = details["prefix_states"]
                indices = sorted({0, len(states) // 2 - 1, len(states) - 1})
                cotangents = torch.autograd.grad(activity, tuple(states[i] for i in indices), retain_graph=True)
                propagation = {5 * (i + 1): gradient_norm((g[:, :model.memory_tokens],))
                               for i, g in zip(indices, cotangents, strict=True)}
                receipt = propagation[5 * len(states)]
            elif root is not None and root.requires_grad:
                task_gradient = torch.autograd.grad(activity, root, retain_graph=True)[0]
                receipt = gradient_norm((task_gradient[:, :model.memory_tokens],))
            loss.backward()
            lora_gradient = gradient_norm(p.grad for p in lora)
            if not torch.isfinite(torch.tensor([lora_gradient, receipt])).all():
                raise FloatingPointError(f"Nonfinite gradients on fit step {step}")
            role_gradient = gradient_norm((model.roles.grad,))
            global_gradient = _clip_gradients(model, args.clip_norm) if args.joint else gradient_norm(
                p.grad for p in trainable)
            optimizer.step()
            record = dict(step=step, source=int(row["source"]), anchor_raw=int(row["anchor_raw"]),
                          candidates=scores.shape[-1], forecast_blocks=row["candidate_actions"].shape[1],
                          real_target_blocks=int(row["observed"].sum()),
                          loss=loss.item(), activity=activity.item(), grounding=grounding.item(),
                          lora_gradient_l2=lora_gradient, role_gradient_l2=role_gradient,
                          global_gradient_preclip_l2=global_gradient, seconds=time.perf_counter()-started)
            if details is not None:
                record.update(menu=row["menu"], goal_id=row["goal_id"],
                              prefix_grounding=details["prefix_grounding"].item(),
                              candidate_grounding=details["candidate_grounding"].item(),
                              prefix_blocks=details["prefix_blocks"], candidate_blocks=details["candidate_blocks"],
                              prefix_gap_rms=details["prefix_gap_rms"].tolist(),
                              prefix_work_rms=details["prefix_work_rms"].tolist(),
                              physical_relative_rms=details["physical_relative_rms"],
                              physical_relative_error_mse=details["physical_relative_error_mse"],
                              activity_prefix_memory_gradient_l2=propagation,
                              clip_applied=global_gradient > args.clip_norm)
            records.append(record)
            encoded = json.dumps(record, allow_nan=False)
            if log is not None:
                log.write(encoded + "\n")
            if step == 1 or step % 12 == 0 or step == len(schedule):
                print(encoded, flush=True)
        after = _fit_probes(model, args.task, probes, args.device, args.temperature, args.grounding_weight)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(task=args.task, temperature=args.temperature, learning_rate=args.lr,
                       grounding_weight=args.grounding_weight, branch_sources=sources,
                       mechanism=model.mechanism, memory_tokens=model.memory_tokens, seed=0, rows=records,
                       complete_fit_pass=args.complete_fit_pass, checkpoint_forecast=args.checkpoint_forecast,
                       clip_norm=args.clip_norm if args.joint else None, fit_probes_before=before, fit_probes_after=after),
                  stream, indent=2, allow_nan=False)
    if args.checkpoint is not None:
        parameters = {name: value.detach().cpu() for name, value in model.named_parameters()
                      if value.requires_grad}
        with args.checkpoint.open("xb") as stream:
            torch.save(dict(task=args.task, visual_dim=model.visual_dim, memory_tokens=model.memory_tokens,
                            mechanism=model.mechanism, parameters=parameters), stream)


if __name__ == "__main__":
    main()
