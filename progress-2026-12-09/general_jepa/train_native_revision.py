"""Train native prediction revision with actual transitions and crossed goal outcomes."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from general_jepa.internal_state import NativeRevision
from general_jepa.lewm_rollout import _native_module
from general_jepa.native_revision_data import load_revision_data
from general_jepa.scoring import euclidean_values, path_cost


SEED = 0
WIDTH = 32
LEARNING_RATE = 3e-4
DEFAULT_STEPS = 128
ROOT = Path(__file__).resolve().parents[1]
ANT_RUNTIME = ROOT / "runs/prbd_lewm_tension_20261130/ant_activity"


def load_host(task, device):
    if task == "pusht":
        host = _native_module("gile_lewm").make_host(task, str(device))
    elif task == "ant":
        sys.path.insert(0, str(ANT_RUNTIME))
        from ant_host import AntHost

        host = AntHost(str(device))
    else:
        raise ValueError(f"Unsupported native revision task {task}")
    return host.eval().requires_grad_(False)


def native_attention(task):
    if task == "ant":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(SDPBackend.MATH)
    return nullcontext()


def replay_prefix(model, row, context_type, predict, history_size, receipt_goal, mode):
    states = row["history_latents"]
    actions = row["history_actions"]
    context = context_type.start(states[:1], history_size)
    work = model.initial(states[:1])
    for index, (action, observed) in enumerate(zip(actions, states[1:], strict=True)):
        action, observed = action[None], observed[None]
        if mode == "full" or (mode == "recent" and index == len(actions) - 1):
            prior = model.predict(context, action, predict, work)
            work = model.receive(work, prior, observed, receipt_goal[None])
        context = context.commit(action, observed)
    return context, work


def predict_candidates(model, row, context_type, predict, history_size, *, mode="full", receipt_goal=None):
    if mode not in {"full", "zero", "recent"}:
        raise ValueError(f"Unsupported prefix calculation {mode}")
    goal = row["goal"] if receipt_goal is None else receipt_goal
    context, work = replay_prefix(model, row, context_type, predict, history_size, goal, mode)
    actions = row["candidate_actions"]
    return model.rollout(context.repeat_interleave(len(actions)), actions, predict, work.expand(len(actions), -1))


def native_score(task, prediction, goal):
    if task == "ant":
        visual = prediction[..., :goal.numel()].double()
        return -(visual - goal.double()).square().sum(-1).amin(-1)
    if task == "pusht":
        return -path_cost(euclidean_values(prediction, goal))
    raise ValueError(f"Unsupported native scoring {task}")


def physical_error(prediction, row):
    first = (prediction[:, 0] - row["actual_first"]).square().mean(-1)
    mask = row["actual_later_mask"]
    later = (prediction[:, 1:][mask] - row["actual_later"][mask]).square().mean(-1)
    return first, later


def observed_preference(row):
    if row["goal_hit"] is not None:
        return row["goal_hit"].to(row["goal"].dtype)
    if row["goal_cost"] is not None:
        return -row["goal_cost"]
    return None


def pair_difference(value, reference):
    indices = torch.triu_indices(reference.numel(), reference.numel(), offset=1, device=reference.device)
    left, right = indices
    difference = reference[left] - reference[right]
    valid = torch.isfinite(difference) & (difference != 0)
    return value[left[valid]] - value[right[valid]], difference[valid].sign()


def objective(task, prediction, row):
    first, later = physical_error(prediction, row)
    transition = torch.cat((first, later)).mean()
    preference = observed_preference(row)
    goal_loss = transition.new_zeros(())
    count = 0
    if preference is not None:
        score = native_score(task, prediction, row["goal"])
        difference, sign = pair_difference(score, preference)
        count = sign.numel()
        if count:
            # Normalize the training logits per goal coordinate. Evaluation uses
            # the original score and candidate order, including its full horizon.
            goal_loss = F.softplus(-sign * difference / row["goal"].numel()).mean().to(transition.dtype)
    return transition, goal_loss, count


def move_row(row, device):
    return {name: value.to(device) if isinstance(value, torch.Tensor) else value for name, value in row.items()}


def has_real_pair(row):
    preference = observed_preference(row)
    if preference is None:
        return False
    valid = preference[torch.isfinite(preference)]
    return bool(valid.numel() > 1 and valid.max() > valid.min())


def train(model, host, context_type, packet, optimizer, steps, device, log_path):
    random_source = random.Random(SEED)
    rows_by_source = defaultdict(list)
    paired_by_source = defaultdict(list)
    for row in packet["fit"]:
        rows_by_source[row["source"]].append(row)
        if has_real_pair(row):
            paired_by_source[row["source"]].append(row)
    if not paired_by_source:
        raise ValueError("The fit split has no actually observed same-root action preferences")
    all_ids, pair_ids = sorted(rows_by_source), sorted(paired_by_source)
    history_size = packet["meta"]["history_size"]
    started = time.monotonic()
    model.train()

    def frozen_predict(states, actions):
        return checkpoint(host.predict, states, actions, use_reentrant=False, preserve_rng_state=False)

    with log_path.open("x", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            source = random_source.choice(all_ids)
            primary = random_source.choice(rows_by_source[source])
            samples = [primary]
            if not has_real_pair(primary):
                pair_source = random_source.choice(pair_ids)
                samples.append(random_source.choice(paired_by_source[pair_source]))
            optimizer.zero_grad(set_to_none=True)
            physical_total = goal_total = 0.0
            pair_total = 0
            for sample in samples:
                row = move_row(sample, device)
                long_rollout = row["candidate_actions"].shape[1] > 8
                predict = frozen_predict if long_rollout else host.predict
                prediction = predict_candidates(model, row, context_type, predict, history_size)
                physical, goal_loss, pairs = objective(packet["task"], prediction, row)
                loss = physical / len(samples) + goal_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite native revision loss at training step {step}")
                loss.backward()
                physical_total += physical.detach().item() / len(samples)
                goal_total += goal_loss.detach().item()
                pair_total += pairs
            optimizer.step()
            entry = dict(step=step, sources=[sample["source"] for sample in samples], pairs=pair_total,
                         physical=physical_total, goal=goal_total, loss=physical_total + goal_total,
                         elapsed_seconds=time.monotonic() - started)
            line = json.dumps(entry, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            if step == 1 or step % 8 == 0 or step == steps:
                print(line, flush=True)


def receipt_goal_donors(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(row["source"], row["condition"], row["history"])].append((index, row))
    donors = {}
    for group in groups.values():
        for index, row in group:
            for _, donor in group:
                if donor["goal_id"] == row["goal_id"] or torch.equal(donor["goal"], row["goal"]):
                    continue
                for feature in ("history_latents", "history_actions", "candidate_actions", "actual_first",
                                "actual_later", "actual_later_mask"):
                    if not torch.equal(donor[feature], row[feature]):
                        raise ValueError(f"Alternative goal changes {feature} for source {row['source']}")
                donors[index] = donor
                break
    return donors


def decision_metrics(task, prediction, row):
    scores = native_score(task, prediction, row["goal"])
    if not torch.isfinite(scores).all():
        raise FloatingPointError(f"Nonfinite candidate score in source {row['source']}")
    choice = int(scores.argmax())
    first, later = physical_error(prediction, row)
    result = dict(choice=choice, scores=scores.cpu().tolist(), first_mse=float(first.mean()),
                  later_mse=float(later.mean()) if later.numel() else None,
                  transition_mse=float(torch.cat((first, later)).mean()),
                  observed_later=int(later.numel()))
    preference = observed_preference(row)
    if preference is not None:
        valid = torch.isfinite(preference)
        difference, sign = pair_difference(scores, preference)
        result.update(pair_accuracy=float((difference.sign() == sign).double().mean()) if sign.numel() else None,
                      comparable_pairs=sign.numel(), observed_preference=preference.cpu().tolist())
        if valid[choice]:
            result.update(selected_regret=float(preference[valid].max() - preference[choice]),
                          selected_result=float(preference[choice] if task == "ant" else -preference[choice]))
    return result


def source_mean(rows, arm, metric):
    by_source = defaultdict(list)
    for row in rows:
        value = row["arms"][arm].get(metric)
        if value is not None:
            by_source[row["source"]].append(value)
    if not by_source:
        return None
    return sum(sum(values) / len(values) for values in by_source.values()) / len(by_source)


def summarize(rows, arms):
    metrics = ("first_mse", "later_mse", "transition_mse", "pair_accuracy", "selected_regret", "selected_result")
    report = dict(sources=len({row["source"] for row in rows}), menus=len(rows))
    for arm in arms:
        report[arm] = {metric: source_mean(rows, arm, metric) for metric in metrics}
    report["choice_changes_from_full"] = {
        arm: sum(row["arms"][arm]["choice"] != row["arms"]["full"]["choice"] for row in rows)
        for arm in arms if arm != "full"
    }
    return report


@torch.no_grad()
def evaluate(model, host, context_type, packet, device, output):
    model.eval()
    rows = packet["dev"]
    donors = receipt_goal_donors(rows)
    history_size = packet["meta"]["history_size"]
    task = packet["task"]
    results = []
    with (output / "DEV_ROWS.jsonl").open("x", encoding="utf-8") as log:
        for index, row in enumerate(rows):
            row = move_row(row, device)
            entry = {field: row[field] for field in ("source", "condition", "history", "goal_id", "goal_settled")}
            entry["arms"] = {}
            predictions = {}
            for arm in ("full", "zero", "recent"):
                predictions[arm] = predict_candidates(model, row, context_type, host.predict, history_size, mode=arm)
            if index in donors:
                donor = donors[index]
                entry["receipt_goal_donor"] = donor["goal_id"]
                predictions["receipt_goal_swap"] = predict_candidates(
                    model, row, context_type, host.predict, history_size, receipt_goal=donor["goal"].to(device))
            for arm, prediction in predictions.items():
                metrics = decision_metrics(task, prediction, row)
                metrics["prediction_delta_from_full_rms"] = float((prediction - predictions["full"]).square().mean().sqrt())
                entry["arms"][arm] = metrics
            results.append(entry)
            log.write(json.dumps(entry, allow_nan=False) + "\n")
            log.flush()
    default_arms = ("full", "zero", "recent")
    useful = [row for row in results if row["arms"]["full"].get("comparable_pairs", 0)]
    unsettled = [row for row in useful if not row["goal_settled"]]
    matched = [row for row in useful if "receipt_goal_swap" in row["arms"]]
    conditions = sorted({tuple(row["condition"]) if isinstance(row["condition"], list) else row["condition"]
                         for row in results}, key=str)
    report = dict(task=task, metadata=packet["meta"], all_menus=summarize(results, default_arms),
                  comparable_menus=summarize(useful, default_arms),
                  unsettled_comparable_menus=summarize(unsettled, default_arms),
                  matched_receipt_goal=summarize(matched, (*default_arms, "receipt_goal_swap")),
                  by_condition=[dict(condition=condition,
                                     **summarize([row for row in useful if row["condition"] == condition], default_arms))
                                for condition in conditions])
    (output / "DEV_SUMMARY.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate frozen weights in a new output directory")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75, device.index)
    packet = load_revision_data(args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    first = packet["fit"][0]
    dimensions = dict(latent_dim=first["history_latents"].shape[-1], goal_dim=first["goal"].numel(), width=WIDTH)
    metadata = dict(task=packet["task"], data_meta=packet["meta"], dimensions=dimensions, seed=SEED)
    config = dict(**metadata, data=str(args.data), steps=args.steps, learning_rate=LEARNING_RATE,
                  checkpoint=str(args.checkpoint) if args.checkpoint else None, host=str(device))
    (args.output / "CONFIG.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    host = load_host(packet["task"], device)
    context_type = _native_module("lewm_context").LatentContext
    torch.manual_seed(SEED)
    model = NativeRevision(**dimensions).to(device)
    with native_attention(packet["task"]):
        if args.checkpoint:
            archive = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            if archive["metadata"] != metadata:
                raise ValueError("Checkpoint and data packet have different native training contracts")
            model.load_state_dict(archive["model"])
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            train(model, host, context_type, packet, optimizer, args.steps, device, args.output / "TRAIN.jsonl")
            temp = args.output / "model.pt.tmp"
            torch.save(dict(model=model.cpu().state_dict(), metadata=metadata), temp)
            temp.replace(args.output / "model.pt")
            model.to(device)
        evaluate(model, host, context_type, packet, device, args.output)


if __name__ == "__main__":
    main()
