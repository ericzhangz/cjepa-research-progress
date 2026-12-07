"""Fit the locked tension flow on natural offline trajectories, with no simulator."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .lewm_rollout import _native_module
from .tension_flow import TensionJEPA, _path_cost


FIT_SOURCES, DEV_SOURCES = 64, 16
WARMUP, RECEIPTS, HORIZON, GOAL_AHEAD = 3, 4, 4, 8
LAST_RECEIPT = WARMUP - 1 + RECEIPTS
MIN_FRAMES = LAST_RECEIPT + GOAL_AHEAD + 1
STEPS, BATCH, SEED = 256, 4, 0
LR, OBS_PROBABILITY, PERTURB_STD = 3e-4, 0.5, 0.1
MODEL_KWARGS = dict(work_dim=64, rank=4, hidden_dim=64, correction_limit=0.5, kappa=0.9)


def load_packet(path, task, host):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if packet.get("task", task) != task:
        raise ValueError("Offline packet task does not match the selected host")
    states, actions = packet["latents"], packet["actions"]
    sources = [int(value) for value in packet["source_ids"]]
    if (states.ndim not in (3, 4) or states.shape[:-2] != actions.shape[:-2]
            or states.shape[-2] != actions.shape[-2] + 1 or states.shape[-2] < MIN_FRAMES
            or states.shape[-1] != host.latent_dim or actions.shape[-1] != host.action_dim
            or len(states) != FIT_SOURCES + DEV_SOURCES or len(sources) != len(states)
            or len(set(sources)) != len(sources)
            or not states.is_floating_point() or not actions.is_floating_point()
            or not torch.isfinite(states).all() or not torch.isfinite(actions).all()):
        raise ValueError("Expected 64 fit then 16 distinct dev trajectories with aligned block data")
    if states.ndim == 3:
        states, actions = states[:, None], actions[:, None]
    device = host.action_mean.device
    return states.to(device, dtype=torch.float32), actions.to(device, dtype=torch.float32), sources


@torch.no_grad()
def fit_scale(host, states, actions):
    states = states.flatten(0, 1)
    actions = actions.flatten(0, 1)
    state_windows = states[:, :-1].unfold(1, WARMUP, 1).transpose(-1, -2).flatten(0, 1)
    action_windows = actions.unfold(1, WARMUP, 1).transpose(-1, -2).flatten(0, 1)
    observed = states[:, WARMUP:].flatten(0, 1)
    sums = observed.new_zeros((host.latent_dim,), dtype=torch.float64)
    for start in range(0, len(observed), 128):
        cut = slice(start, start + 128)
        prior = host.predict(state_windows[cut].contiguous(), action_windows[cut].contiguous())
        sums += (observed[cut] - prior).double().square().sum(0)
    return (sums / len(observed)).sqrt().float().clamp_min(1e-3), len(observed)


def select_windows(states, actions, indices, random):
    slot = torch.randint(states.shape[1], (len(indices),), generator=random)
    first = torch.randint(states.shape[-2] - MIN_FRAMES + 1, (len(indices),), generator=random)
    i, j, t = (array.to(states.device) for array in (indices, slot, first))
    frames = t[:, None] + torch.arange(MIN_FRAMES, device=states.device)
    return states[i[:, None], j[:, None], frames], actions[i[:, None], j[:, None], frames[:, :-1]]


def prepare_prefix(model, states, actions, masks):
    context_type = _native_module("lewm_context").LatentContext
    context = context_type(states[:, :WARMUP], actions[:, :WARMUP - 1], model.host.history_length)
    goal = states[:, LAST_RECEIPT + GOAL_AHEAD]
    work = model.initial_work(goal)
    ranks = []
    for tick in range(WARMUP - 1, LAST_RECEIPT):
        previous_work = work
        prepared = model.prepare(context, work, actions[:, tick], goal)
        accepted = model.receive(prepared, states[:, tick + 1])
        predicted = model.receive(prepared, None)
        visible = masks[:, tick - WARMUP + 1, None]
        work = torch.where(visible, accepted.work, predicted.work)
        context = replace(accepted.context, states=torch.where(visible[:, :, None],
                          accepted.context.states, predicted.context.states))
        with torch.no_grad():
            ranks.append(torch.linalg.matrix_rank(prepared.basis).float().mean())
    return context, previous_work, work, goal, torch.stack(ranks).mean()


def masked_mean(values, mask):
    return (values * mask.to(values.dtype)).sum() / mask.sum().clamp_min(1)


def batch_loss(model, states, actions, random):
    masks = torch.rand((len(states), RECEIPTS), generator=random).to(states.device) < OBS_PROBABILITY
    context, previous_work, work, goal, rank = prepare_prefix(model, states, actions, masks)
    real = actions[:, LAST_RECEIPT:LAST_RECEIPT + HORIZON]
    noise = torch.randn(real.shape, generator=random).to(real) * PERTURB_STD
    mean, std = model.host.action_mean, model.host.action_std
    altered = ((real + noise).unflatten(-1, (model.host.frameskip, 2)) * std + mean).clamp(-1, 1)
    branches = torch.stack((real, ((altered - mean) / std).flatten(-2)), dim=1)
    forecast = model.forecast(context, work, branches, goal)
    scores = torch.stack((forecast.modulated_cost, forecast.star_cost), dim=1)
    observed = states[:, LAST_RECEIPT + 1:LAST_RECEIPT + HORIZON + 1]
    actual = _path_cost(((observed - goal[:, None]) / model.scale).square().mean(-1))
    calibration = F.smooth_l1_loss(scores[..., 0], actual[:, None].expand_as(scores[..., 0]))
    physical = ((forecast.modulated[:, 0] - observed) / model.scale).square().mean()

    delta = scores[..., 0] - scores[..., 1]
    with torch.no_grad():
        # The recorded action is the factual target. The perturbed action is
        # an auxiliary preference only where the frozen model supports it.
        zero_delta = forecast.native_cost[:, 0] - forecast.native_cost[:, 1]
        supported = (zero_delta < 0)[:, None].expand_as(delta)
        wrong = model.forecast(context, work.roll(1, 0), branches, goal)
        wrong_scores = torch.stack((wrong.modulated_cost, wrong.star_cost), dim=1)
        shuffled_delta = wrong_scores[..., 0] - wrong_scores[..., 1]
    ordering = masked_mean(F.softplus(delta + 0.1), supported)
    causal = 0.5 * (masked_mean(F.softplus(delta - zero_delta[:, None] + 0.05), supported)
                    + masked_mean(F.softplus(delta - shuffled_delta + 0.05), supported))

    # Recorded trajectories may have to move away from a goal while turning.
    # Apply the temporal margin where logged standardized distance decreased.
    prev, curr = states[:, LAST_RECEIPT - 1], states[:, LAST_RECEIPT]
    closer = (((curr - goal) / model.scale).square().mean(-1)
              < ((prev - goal) / model.scale).square().mean(-1))
    old_v = model.star_potential(prev[:, None, None], goal, previous_work).flatten() * (2 / model.dim)
    new_v = model.star_potential(curr[:, None, None], goal, work).flatten() * (2 / model.dim)
    progress = masked_mean(F.softplus(new_v - old_v + 0.05), closer)

    basis = model.star_basis(work).reshape(-1, model.dim, model.rank)
    unit = F.normalize(basis, dim=-2)
    gram = unit.mT @ unit
    off_diagonal = ~torch.eye(model.rank, dtype=torch.bool, device=gram.device)
    spectral = (torch.linalg.matrix_norm(basis) - 1).clamp_min(0).square().mean()
    cosine = gram[..., off_diagonal].square().mean()
    offset_penalty = forecast.offset.square().mean()
    terms = dict(calibration=calibration, physical=physical, ordering=ordering, progress=progress,
                 causal=causal, spectrum=spectral, cosine=cosine, offset_penalty=offset_penalty,
                 valid_ordering_fraction=supported.float().mean(), progress_fraction=closer.float().mean(),
                 observed_fraction=masks.float().mean(), effective_rank=rank,
                 work_rms=work.square().mean().sqrt(), offset_rms=offset_penalty.sqrt())
    loss = calibration + physical + ordering + 0.5 * progress + causal + spectral + cosine + offset_penalty
    return loss, terms


def evaluate(model, states, actions):
    model.eval()
    eval_random = torch.Generator().manual_seed(SEED)
    rows = []
    with torch.no_grad():
        for ids in torch.arange(FIT_SOURCES, FIT_SOURCES + DEV_SOURCES).split(BATCH):
            s, a = select_windows(states, actions, ids, eval_random)
            loss, terms = batch_loss(model, s, a, eval_random)
            rows.append(dict(loss=loss.item(), **{key: value.item() for key, value in terms.items()}))
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def run(task, packet_path, output, device):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    host = _native_module("gile_lewm").make_host(task, device)
    states, actions, sources = load_packet(packet_path, task, host)
    scale, n_residual = fit_scale(host, states[:FIT_SOURCES], actions[:FIT_SOURCES])
    model = TensionJEPA(host, scale, **MODEL_KWARGS)
    learnable = dict((key, value) for key, value in model.named_parameters() if value.requires_grad)
    optimizer = torch.optim.Adam(learnable.values(), lr=LR)
    generator = torch.Generator().manual_seed(SEED)
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(task=task, packet=str(packet_path), device=device, fit_ids=sources[:FIT_SOURCES],
                    dev_ids=sources[FIT_SOURCES:], scale_residuals=n_residual, seed=SEED, steps=STEPS,
                    batch=BATCH, model_kwargs=MODEL_KWARGS, lr=LR, horizon=HORIZON, receipts=RECEIPTS,
                    observation_probability=OBS_PROBABILITY, goal_ahead=GOAL_AHEAD,
                    perturb_std_normalized=PERTURB_STD, training_simulator_steps=0,
                    source_path_policy="Factual anchors and fixed, frozen-model auxiliary perturbed preferences")
    with (output / "TRAIN_CONFIG.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
    started = time.perf_counter()
    with (output / "TRAIN.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        def record(row):
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if row["split"] == "dev" or row["step"] == 1:
                print(task, json.dumps(row, allow_nan=False), flush=True)
        record(dict(step=0, split="dev", **evaluate(model, states, actions)))
        for step in range(1, STEPS + 1):
            model.train()
            ids = torch.randperm(FIT_SOURCES, generator=generator)[:BATCH]
            state, action = select_windows(states, actions, ids, generator)
            optimizer.zero_grad(set_to_none=True)
            loss, terms = batch_loss(model, state, action, generator)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            loss.backward()
            grad_rms = {key: (value.grad.square().mean().sqrt().item() if value.grad is not None else 0.)
                        for key, value in learnable.items()}
            optimizer.step()
            record(dict(step=step, split="fit", source_ids=[sources[i] for i in ids.tolist()],
                        loss=loss.item(), grad_rms=grad_rms,
                        **{key: value.item() for key, value in terms.items()}))
            if step % 64 == 0:
                record(dict(step=step, split="dev", **evaluate(model, states, actions)))
    torch.save(dict(task=task, scale=scale.cpu(), model_kwargs=MODEL_KWARGS, steps=STEPS,
                    learned={key: value.detach().cpu() for key, value in learnable.items()},
                    elapsed_s=time.perf_counter() - started), output / "model.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("pusht", "fourroom"), required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    run(args.task, args.packet, args.output, args.device)


if __name__ == "__main__":
    main()
