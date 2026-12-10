"""Fit the single-state LeWM on archived same-root, actually executed branches."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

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


def objective(model, task, row, *, temperature, grounding_weight, root=None):
    goal = row["goal"][None]
    state = factual_state(model, row) if root is None else root
    branches = row["candidate_actions"][None]
    predicted = model.rollout(state, branches, goal)
    cost = row["cost"][None]
    scores = planner_cost(task, predicted, goal)
    activity = expected_activity_cost(scores, cost, torch.isfinite(cost), temperature=temperature).mean()
    grounding = visual_grounding_loss(predicted, row["actual"][None], row["observed"][None]).mean()
    return activity + grounding_weight * grounding, activity, grounding, scores


def gradient_norm(gradients):
    squared = [g.detach().float().square().sum() for g in gradients if g is not None]
    return torch.stack(squared).sum().sqrt().item() if squared else 0.0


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
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--grounding-weight", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--memory-tokens", type=int, default=2)
    parser.add_argument("--joint", action="store_true", help="fit the AntMaze joint predictive dynamics")
    parser.add_argument("--warm-start", type=Path, help="load compatible trainable tensors after nominal distillation")
    parser.add_argument("--intervention-root", type=Path, help="replayed real same-root menus for PushT or FourRoom")
    parser.add_argument("--evaluate-heldout", action="store_true", help="score captured heldout same-root menus without fitting")
    parser.add_argument("--checkpoint", type=Path, help="save trained tensors for the same released host")
    args = parser.parse_args()
    if args.joint and (args.task != "ant" or args.memory_tokens != 2):
        parser.error("The joint training route uses the audited two-slot AntMaze model")
    if args.evaluate_heldout and args.intervention_root is None:
        parser.error("Heldout evaluation requires a captured intervention archive")
    if (not args.evaluate_heldout and (args.steps is None or args.steps < 1)) or args.grounding_weight <= 0 or args.lr <= 0:
        parser.error("Steps, grounding weight and learning rate must be positive")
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
    rng = random.Random(0)
    records = []
    with native_attention(args.task):
        for step in range(1, args.steps + 1):
            row = rng.choice(by_source[rng.choice(sources)])
            row = {key: value.to(args.device) if isinstance(value, torch.Tensor) else value
                   for key, value in row.items()}
            optimizer.zero_grad(set_to_none=True)
            root = factual_state(model, row)
            loss, activity, grounding, scores = objective(model, args.task, row,
                                                           temperature=args.temperature,
                                                           grounding_weight=args.grounding_weight, root=root)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite objective on fit step {step}")
            receipt = 0.0
            if root.requires_grad:
                task_gradient = torch.autograd.grad(activity, root, retain_graph=True)[0]
                receipt = gradient_norm((task_gradient[:, :model.memory_tokens],))
            loss.backward()
            lora_gradient = gradient_norm(p.grad for p in lora)
            if not torch.isfinite(torch.tensor([lora_gradient, receipt])).all():
                raise FloatingPointError(f"Nonfinite gradients on fit step {step}")
            optimizer.step()
            record = dict(step=step, source=int(row["source"]), anchor_raw=int(row["anchor_raw"]),
                          candidates=scores.shape[-1], forecast_blocks=row["candidate_actions"].shape[1],
                          real_target_blocks=int(row["observed"].sum()),
                          loss=loss.item(), activity=activity.item(), grounding=grounding.item(),
                          lora_gradient_l2=lora_gradient, activity_root_memory_gradient_l2=receipt)
            records.append(record)
            print(json.dumps(record, allow_nan=False), flush=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(task=args.task, temperature=args.temperature, learning_rate=args.lr,
                       grounding_weight=args.grounding_weight, branch_sources=sources,
                       mechanism=model.mechanism, memory_tokens=model.memory_tokens, seed=0, rows=records),
                  stream, indent=2, allow_nan=False)
    if args.checkpoint is not None:
        parameters = {name: value.detach().cpu() for name, value in model.named_parameters()
                      if value.requires_grad}
        with args.checkpoint.open("xb") as stream:
            torch.save(dict(task=args.task, visual_dim=model.visual_dim, memory_tokens=model.memory_tokens,
                            mechanism=model.mechanism, parameters=parameters), stream)


if __name__ == "__main__":
    main()
