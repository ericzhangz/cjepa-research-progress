"""Warm-start stateful PushT on the released three-frame predictor's forecasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from general_jepa.lewm_rollout import _native_module
from general_jepa.train_subconscious import load_packet


DATA = Path(__file__).resolve().parent / "results/subconscious_20261208/data/pusht.pt"
HISTORY = 3
HORIZON = 5
BLOCK = 5
SEED = 0
BATCH = 4


def nominal_windows(record, generator):
    """A matched factual prefix and a private five-block command tape."""
    states, actions = record["states"], record["actions"]
    total = HISTORY + HORIZON
    if len(states) < total or len(actions) != (len(states) - 1) * BLOCK:
        raise ValueError("PushT source does not contain the complete nominal teacher window")
    start = int(torch.randint(len(states) - total + 1, (), generator=generator))
    states = states[start:start + total]
    actions = actions.reshape(len(record["states"]) - 1, -1)[start:start + total - 1]
    return states, actions


def predictions(model, teacher, context_type, batch, device):
    states, actions = (torch.stack(values).to(device) for values in zip(*batch, strict=True))
    # The teacher is goal-blind and the nominal packet has no original goal field.
    goal = states.new_zeros((len(states), model.visual_dim))
    received, future = actions[:, :HISTORY - 1], actions[:, HISTORY - 1:]
    with torch.no_grad():
        context = context_type(states[:, :HISTORY], received, HISTORY)
        target = context.rollout(future, teacher.predict)
    root = model.initial(states[:, 0])
    for action, observation in zip(received.unbind(1), states[:, 1:HISTORY].unbind(1), strict=True):
        root = model.assimilate(model.unfold(root, action, goal), observation, goal)
    prediction = model.rollout(root, future[:, None], goal)[:, 0]
    return prediction, target, states[:, HISTORY:]


@torch.no_grad()
def metrics(model, teacher, context_type, windows, device):
    errors = {"to_teacher": [], "to_fact": [], "teacher_to_fact": []}
    for start in range(0, len(windows), BATCH):
        prediction, target, latent = predictions(model, teacher, context_type, windows[start:start + BATCH], device)
        for name, difference in (("to_teacher", prediction - target), ("to_fact", prediction - latent),
                                 ("teacher_to_fact", target - latent)):
            errors[name].extend(difference.square().mean(-1).tolist())
    result = {"sources": len(windows)}
    for name, values in errors.items():
        by_horizon = torch.tensor(values, dtype=torch.float64).mean(0)
        result[f"mean_mse_{name}"] = by_horizon.mean().item()
        result[f"horizon_mse_{name}"] = by_horizon.tolist()
    return result


def measure(model, teacher, context_type, probes, device):
    model.eval()
    return {split: metrics(model, teacher, context_type, windows, device)
            for split, windows in probes.items()}


def train(model, teacher, context_type, rows, steps, lr, output, device):
    model.train()
    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=lr)
    generator = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(rows), generator=generator).tolist()
    offset = 0
    with output.open("x", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            if offset >= len(rows):
                order = torch.randperm(len(rows), generator=generator).tolist()
                offset = 0
            group = [rows[index] for index in order[offset:offset + BATCH]]
            offset += BATCH
            batch = [nominal_windows(row, generator) for row in group]
            optimizer.zero_grad(set_to_none=True)
            result, target, _ = predictions(model, teacher, context_type, batch, device)
            loss = (result - target).square().mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite nominal teacher loss at step {step}")
            loss.backward()
            optimizer.step()
            record = dict(step=step, sources=[row["source_id"] for row in group], mse_to_teacher=loss.item())
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            if step == 1 or step % 16 == 0 or step == steps:
                print(json.dumps(record, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--memory-tokens", type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    if args.steps < 1 or args.lr <= 0:
        parser.error("Use positive steps and learning rate")

    from general_jepa.stateful_jepa import StatefulJEPA

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75)
    packet = load_packet(args.data, "pusht")
    probe_rng = torch.Generator().manual_seed(SEED + 1)
    probes = {s: [nominal_windows(row, probe_rng) for row in packet[s]] for s in ("fit", "dev")}
    make_host = _native_module("gile_lewm").make_host
    teacher = make_host("pusht", args.device).eval().requires_grad_(False)
    if teacher.history_length != HISTORY:
        raise ValueError("This distillation requires the released three-frame PushT predictor")
    student_host = make_host("pusht", args.device)
    model = StatefulJEPA(student_host, visual_dim=teacher.latent_dim, memory_tokens=args.memory_tokens)
    context_type = _native_module("lewm_context").LatentContext
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(task="pusht", steps=args.steps, learning_rate=args.lr, seed=SEED,
                  data=str(args.data), device=args.device, batch_size=BATCH, memory_tokens=args.memory_tokens,
                  teacher_history=HISTORY, forecast_horizon=HORIZON, goal="neutral zero latent",
                  source_ids={s: [row["source_id"] for row in packet[s]] for s in ("fit", "dev")})
    (args.output / "CONFIG.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    before = measure(model, teacher, context_type, probes, args.device)
    train(model, teacher, context_type, packet["fit"], args.steps, args.lr,
          args.output / "TRAIN.jsonl", args.device)
    after = measure(model, teacher, context_type, probes, args.device)
    report = dict(before=before, after=after, steps=args.steps)
    (args.output / "SUMMARY.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    parameters = {name: param.detach().cpu() for name, param in model.named_parameters() if param.requires_grad}
    torch.save(dict(task="pusht", visual_dim=model.visual_dim, memory_tokens=args.memory_tokens,
                    parameters=parameters), args.output / "model.pt")
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
