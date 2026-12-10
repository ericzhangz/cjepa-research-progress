"""Fit the continuous potential to observed full-window suffixes."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .lewm_rollout import _native_module
from .scoring import PATH_WEIGHT, euclidean_values
from .subconscious_jepa import SCHEMA, SubconsciousJEPA


STEPS, BATCH, LR, SEED = 1000, 16, 3e-4, 0
BLOCK = 5
MAX_FRAGMENT_BLOCKS = 16
OBS_PROBABILITY = 0.5
GAIN_MIN = 0.7
HUBER_DELTA = 1.0
RECEPTION_CONSISTENCY_WEIGHT = 0.05
RECEPTION_FIELDS = ("receipt_legal", "receipt_strength", "receipt_write_rms",
                    "receipt_raw_residual_delta", "receipt_scaled_residual_delta")


def load_packet(path, task):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if packet["task"] != task or not packet["fit"] or not packet["dev"]:
        raise ValueError("A matching packet with nonempty fit and dev splits is required")
    for split in ("fit", "dev"):
        for row in packet[split]:
            z, a = row["states"], row["actions"]
            if (z.ndim != 2 or z.shape[-1] != 192 or len(z) < 8 or
                    a.shape != ((len(z) - 1) * BLOCK, 2)
                    or not torch.isfinite(z).all() or not torch.isfinite(a).all()):
                raise ValueError("Expected a native-block-aligned episode of at least 35 raw steps")
    fit_sources = {row["source_id"] for row in packet["fit"]}
    dev_sources = {row["source_id"] for row in packet["dev"]}
    if fit_sources & dev_sources:
        raise ValueError("The same raw source occurs in fit and dev")
    return packet


def random_int(low, high, random):
    return int(torch.randint(low, high, (), generator=random))


def sample(row, random):
    states, actions = row["states"], row["actions"]
    blocks = min(MAX_FRAGMENT_BLOCKS, len(states) - 1)
    start = random_int(0, len(states) - blocks, random)
    states = states[start:start + blocks + 1]
    actions = actions[start * BLOCK:(start + blocks) * BLOCK].reshape(blocks, -1)
    goal_tick = random_int((blocks + 1) // 2, blocks, random)
    roots = torch.randperm(blocks - 3, generator=random)[:2].add(2).sort().values
    return states, actions, goal_tick, roots


def shuffled_indices(sources, active):
    """Choose another source with a real prefix at this same anchor time."""
    positions = torch.arange(len(sources))
    for shift in range(1, len(sources)):
        indices = positions.roll(shift)
        if ((sources != sources[indices]) & active[indices]).all():
            return indices
    different = (sources[:, None] != sources[None, :]) & active[None, :]
    return torch.where(different.any(1), different.int().argmax(1), positions)


def nominal_commands(actions, gains, host, task):
    """Re-label the command while preserving the logged execution under the gain law."""
    raw = actions.unflatten(-1, (BLOCK, -1)) * host.action_std + host.action_mean
    # FourRoom clips nominal commands before the gain is applied. Retain the
    # nominal log when this inverse would require a command outside its Box.
    if task == "fourroom":
        admissible = (raw.abs() <= gains[:, None, None, None]).flatten(1).all(1)
        gains = torch.where(admissible, gains, 1)
    nominal = raw / gains[:, None, None, None]
    packed = ((nominal - host.action_mean) / host.action_std).flatten(-2)
    return torch.where(gains[:, None, None] == 1, actions, packed), gains


def make_batch(rows, random, host, task, device, *, augment):
    fragments = [sample(row, random) for row in rows]
    z = torch.nn.utils.rnn.pad_sequence([item[0] for item in fragments], batch_first=True).to(device)
    a = torch.nn.utils.rnn.pad_sequence([item[1] for item in fragments], batch_first=True).to(device)
    goals = torch.stack([item[0][item[2]] for item in fragments]).to(device)
    roots = torch.stack([item[3] for item in fragments])
    ends = torch.tensor([len(item[0]) - 1 for item in fragments])
    seen = torch.rand((len(rows), int(roots.max()) + 1), generator=random) < OBS_PROBABILITY
    gains = a.new_ones(len(rows))
    if augment:
        gains = GAIN_MIN + (1 - GAIN_MIN) * torch.rand(len(rows), generator=random).to(device)
        a, gains = nominal_commands(a, gains, host, task)
    return z, a, goals, roots, ends, torch.tensor([row["source_id"] for row in rows]), seen.to(device), gains


@torch.no_grad()
def factual_costs(states, goals, ends):
    """Label candidate end k from the real suffix after k, including departures.

    Y_k = d(s_end,g) + PATH_WEIGHT * sum_{j=k+1}^{end-1} d(s_j,g).
    The terminal frame is counted once. Padded frames contribute nothing.
    """
    values = euclidean_values(states, goals[:, None])
    tick = torch.arange(states.shape[1], device=states.device)
    ends = ends.to(device=states.device, dtype=torch.long)
    if ends.shape != (len(states),) or bool(((ends < 0) | (ends >= states.shape[1])).any()):
        raise ValueError("Each suffix needs a valid recorded terminal index")
    valid = tick <= ends[:, None]
    stages = torch.where(tick < ends[:, None], PATH_WEIGHT * values, 0)
    future = torch.cat((stages[:, 1:], stages[:, :1] * 0), -1)
    terminal = values.gather(1, ends[:, None])
    logged = terminal + future.flip(-1).cumsum(-1).flip(-1)
    return torch.where(valid, logged, 0)


def rms(value):
    """Finite first derivative at zero, unlike sqrt(mean(square(value)))."""
    return torch.linalg.vector_norm(value, dim=-1) / math.sqrt(value.shape[-1])


def batch_predictions(model, matched, batch):
    z, a, goals, roots, ends, sources, seen, _ = batch
    Context = _native_module("lewm_context").LatentContext
    context = Context(z[:, :3], a[:, :2], model.host.history_length)
    work = model.initial_work(goals)
    counter_work = work
    receipt_strength = goals.new_zeros(len(goals))
    receipt_write_rms = goals.new_zeros(len(goals))
    receipt_legal = torch.zeros(len(goals), device=z.device, dtype=torch.bool)
    predictions = defaultdict(list)
    logged = factual_costs(z, goals, ends)
    prior_records = []
    recorded_ends = ends.to(z.device)

    def subset(ctx, sel):
        return Context(ctx.states[sel], ctx.actions[sel], ctx.history_size)

    for tick in range(2, int(roots.max()) + 1):
        command = a[:, tick]
        with torch.no_grad():
            prior = context.prior(command, model.host.predict)
        observed = z[:, tick + 1]
        present = seen[:, tick - 2] & (recorded_ends >= tick + 1)
        slot = (roots == tick).any(1).to(z.device)
        if bool((slot & (recorded_ends < tick + 1)).any()):
            raise ValueError("A sampled candidate needs its real recorded endpoint")
        sel = slot.nonzero(as_tuple=True)[0]
        if len(sel):
            root_context = subset(context, sel)
            g, p, b = goals[sel], prior[sel], command[sel]
            private = model.advance_block(root_context, work[sel], b, g, prior=p)
            full = model.potential(p, private.work, g)
            counter_private = model.advance_block(root_context, counter_work[sel], b, g, prior=p)
            raw_delta = model.residual(p, private.work, g) - model.residual(p, counter_private.work, g)
            target = logged[sel, tick + 1]
            matched_end = matched.advance_block(root_context, matched.initial_work(g), b, g, prior=p)
            history = matched.potential(p, matched_end.work, g)

            with torch.no_grad():
                donor = shuffled_indices(sources, ends >= tick).to(z.device)[sel]
                donor_valid = donor != sel
                wrong = model.initial_work(g)
                # Same receiver goal, different source's actually arrived history.
                for ctx, control, previous_prior, arrival, visible in prior_records:
                    wrong = model.advance_block(subset(ctx, donor), wrong, control[donor], g,
                                                arrival[donor], visible[donor], previous_prior[donor]).work
                wrong_end = model.advance_block(root_context, wrong, b, g, prior=p)
                zero = model.potential(p, torch.zeros_like(private.work), g)
                shuf = model.potential(p, wrong_end.work, g)

            for name, value in (
                ("full_subconscious", full), ("history_encoder_matched", history),
                ("ablation_zero_u", zero), ("ablation_shuffled_u", shuf),
                ("native_euclidean", euclidean_values(p, g)), ("shuffle_valid", donor_valid),
                ("active_work", (private.work != 0).any(-1)), ("logged", target),
                ("receipt_legal", receipt_legal[sel]), ("receipt_strength", receipt_strength[sel]),
                ("receipt_write_rms", receipt_write_rms[sel]),
                ("receipt_raw_residual_delta", raw_delta),
                ("receipt_scaled_residual_delta", raw_delta.abs() / (1 + target.abs())),
            ):
                predictions[name].append(value)
        if tick < int(roots.max()):
            updated = model.advance_block(context, work, command, goals, observed, present, prior)
            # A fresh real receipt starts its counterfactual from the SAME full
            # incoming state. During subsequent missing observations, continue
            # both states until the same sampled candidate consumes them.
            counter_incoming = torch.where(present[:, None], work, counter_work)
            counter = model.advance_block(context, counter_incoming, command, goals,
                                          observed, present, prior, innovation_weight=0.0)
            evidence_rms = rms(updated.innovation).detach()
            receipt_strength = torch.where(present, evidence_rms.tanh(), receipt_strength)
            receipt_write_rms = torch.where(present, rms(updated.work - counter.work), receipt_write_rms)
            receipt_legal = torch.where(present, evidence_rms > 0, receipt_legal)
            counter_work = counter.work
            prior_records.append((context, command, prior, observed, present))
            context, work = updated.context, updated.work
    if not predictions:
        raise ValueError("No sampled candidate anchors")
    return {key: torch.cat(values) for key, values in predictions.items()}


def huber(predicted, target):
    return F.huber_loss(predicted, target, reduction="none", delta=HUBER_DELTA)


def reception_consistency(pred):
    legal = pred["receipt_legal"]
    if not bool(legal.any()):
        return pred["receipt_write_rms"].sum() * 0
    strength = pred["receipt_strength"][legal]
    write = (strength - pred["receipt_write_rms"][legal]).clamp_min(0).square()
    read = (strength - pred["receipt_scaled_residual_delta"][legal]).clamp_min(0).square()
    return 0.5 * (write + read).mean()


def reception_diagnostics(pred):
    legal = pred["receipt_legal"]
    count = int(legal.sum())

    def average(name, absolute=False):
        if not count:
            return None
        value = pred[name][legal].detach()
        return float((value.abs() if absolute else value).mean())

    return dict(anchors=len(legal), active_work_anchors=int(pred["active_work"].sum()),
                eligible_anchors=count,
                mean_strength=average("receipt_strength"), mean_write_rms=average("receipt_write_rms"),
                mean_abs_raw_residual_delta=average("receipt_raw_residual_delta", True),
                mean_scaled_residual_delta=average("receipt_scaled_residual_delta"),
                consistency_loss=float(reception_consistency(pred).detach()))


def losses(pred):
    actual = pred["logged"]
    full_terms = huber(pred["full_subconscious"], actual)
    full = full_terms.mean()
    zero = huber(pred["ablation_zero_u"].detach(), actual).mean()
    valid = pred["shuffle_valid"]
    if valid.any():
        shuf = huber(pred["ablation_shuffled_u"][valid].detach(), actual[valid]).mean()
        causal = 0.5 * (F.softplus(full - zero) + F.softplus(full_terms[valid].mean() - shuf))
    else:
        causal = F.softplus(full - zero)
    history = huber(pred["history_encoder_matched"], actual).mean()
    reception = reception_consistency(pred)
    return full + 0.5 * causal + history + RECEPTION_CONSISTENCY_WEIGHT * reception, full, causal, history, reception


@torch.no_grad()
def evaluate(model, matched, records, device):
    random = torch.Generator().manual_seed(SEED + 1)
    total = defaultdict(list)
    paired = defaultdict(list)
    diagnostics = defaultdict(list)
    for start in range(0, len(records), BATCH):
        rows = records[start:start + BATCH]
        preds = batch_predictions(model, matched, make_batch(rows, random, model.host, None, device,
                                                            augment=False))
        actual = preds.pop("logged")
        valid = preds.pop("shuffle_valid")
        for name in ("active_work", *RECEPTION_FIELDS):
            diagnostics[name].append(preds.pop(name))
        for name, value in preds.items():
            error = (value - actual).abs()
            paired[name].append(error[valid].cpu())
            total[name].append(error[valid].cpu() if name == "ablation_shuffled_u" else error.cpu())
    values = {name: torch.cat(rows) for name, rows in total.items()}
    return dict(cases=len(values["full_subconscious"]), shuffle_cases=len(values["ablation_shuffled_u"]),
                reception_diagnostics=reception_diagnostics({name: torch.cat(items) for name, items in diagnostics.items()}),
                logged_cost_mae={name: float(error.mean()) if len(error) else None
                                 for name, error in values.items()},
                matched_shuffle_subset_mae={name: float(torch.cat(errors).mean()) if len(
                    values["ablation_shuffled_u"]) else None for name, errors in paired.items()})


def learned(model):
    return {name: param.detach().cpu().clone() for name, param in model.state_dict().items()
            if not name.startswith("host.")}


def load_checkpoint(task, checkpoint, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("schema") != SCHEMA or payload["task"] != task or payload["steps"] != STEPS:
        raise ValueError("Expected a completed zero-drift additive-potential checkpoint for the selected task")
    host = _native_module("gile_lewm").make_host(task, device)
    model = SubconsciousJEPA(host).to(device)
    matched = SubconsciousJEPA(host, history_encoder=True).to(device)
    for module, key in ((model, "learned"), (matched, "history_learned")):
        expected = {name for name in module.state_dict() if not name.startswith("host.")}
        if set(payload[key]) != expected:
            raise ValueError(f"Unexpected parameter set in {key}")
        module.load_state_dict(payload[key], strict=False)
        module.eval().requires_grad_(False)
    return model, matched, payload


def run(task, data, output, device):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    packet = load_packet(data, task)
    host = _native_module("gile_lewm").make_host(task, device)
    model = SubconsciousJEPA(host).to(device)
    matched = SubconsciousJEPA(host, history_encoder=True).to(device)
    params = [p for module in (model, matched) for p in module.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=LR)
    random = torch.Generator().manual_seed(SEED)
    groups = defaultdict(list)
    for row in packet["fit"]:
        groups[row["source_id"]].append(row)
    keys = sorted(groups)
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(schema=SCHEMA, task=task, seed=SEED, steps=STEPS, batch=BATCH, lr=LR, data=str(data),
                    source_counts=dict(fit=len(keys), dev=len({r["source_id"] for r in packet["dev"]})),
                    segment_counts={s: len(packet[s]) for s in ("fit", "dev")},
                    max_fragment_raw=MAX_FRAGMENT_BLOCKS * BLOCK, candidate_raw=BLOCK, backup_raw=BLOCK,
                    observation_probability=OBS_PROBABILITY, anchors_per_fragment=2,
                    path_weight=PATH_WEIGHT, huber_delta=HUBER_DELTA,
                    reception_consistency_weight=RECEPTION_CONSISTENCY_WEIGHT,
                    supervision="Y_k=d(s_end,g)+path_weight*sum_{j=k+1}^{end-1}d(s_j,g); exact recorded suffix, no bootstrap or first-hit masking",
                    hindsight_goal="Latter half of the fragment, excluding its final frame",
                    anchors="Two anchors sampled from 2 through blocks-2, inclusive, including after the goal",
                    reception_consistency="Latest real nonzero receipt, same incoming full state and facts with only innovation removed; average legal receipt/candidate samples, including repeated receipts at different candidates",
                    proposed_gain_min=GAIN_MIN,
                    parameter_counts={n: sum(p.numel() for p in m.parameters() if p.requires_grad)
                                      for n, m in (("full", model), ("history", matched))},
                    labels="Observed full-window factual suffix under a fixed hindsight latent goal; no unexecuted outcome labels")
    config_path = output / "TRAIN_CONFIG.json"
    config = json.dumps(protocol, indent=2)
    if config_path.exists() and config_path.read_text(encoding="utf-8") != config:
        raise ValueError("Training protocol changed for an existing output directory")
    config_path.write_text(config, encoding="utf-8")
    best = {"full_subconscious": (float("inf"), 0, None),
            "history_encoder_matched": (float("inf"), 0, None)}
    resume_path = output / "RESUME.pt"
    first_step = 0
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        if saved.get("schema") != SCHEMA:
            raise ValueError("Resume state does not match the zero-drift additive-potential schema")
        model.load_state_dict(saved["current"], strict=False)
        matched.load_state_dict(saved["history_current"], strict=False)
        optimizer.load_state_dict(saved["optimizer"])
        random.set_state(saved["random"])
        torch.set_rng_state(saved["torch_random"])
        best = saved["best"]
        first_step = saved["step"] + 1
    start = time.perf_counter()
    with (output / "TRAIN.jsonl").open("a", encoding="utf-8", buffering=1) as log:
        if first_step:
            print(json.dumps(dict(split="resume", step=first_step - 1)), file=log)
        for step in range(first_step, STEPS + 1):
            if step:
                selected = torch.randperm(len(keys), generator=random)[:BATCH].tolist()
                rows = [groups[keys[i]][random_int(0, len(groups[keys[i]]), random)] for i in selected]
                model.train()
                matched.train()
                optimizer.zero_grad(set_to_none=True)
                batch = make_batch(rows, random, host, task, device, augment=True)
                predicted = batch_predictions(model, matched, batch)
                loss, full, causal, history, reception = losses(predicted)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at {step}")
                loss.backward()
                optimizer.step()
                print(json.dumps(dict(split="fit", step=step, loss=float(loss.detach()),
                                      effective_gain_count=int((batch[-1] < 1).sum()),
                                      huber=float(full.detach()), causal=float(causal.detach()),
                                      matched=float(history.detach()), reception=float(reception.detach()),
                                      reception_diagnostics=reception_diagnostics(predicted)), allow_nan=False), file=log)
            if step % 50 == 0 or step == STEPS:
                model.eval()
                matched.eval()
                row = evaluate(model, matched, packet["dev"], device)
                record = dict(step=step, split="dev", seconds=time.perf_counter() - start, **row)
                print(json.dumps(record, allow_nan=False), file=log)
                print(json.dumps(record, allow_nan=False), flush=True)
                for name, module in (("full_subconscious", model), ("history_encoder_matched", matched)):
                    score = row["logged_cost_mae"][name]
                    if score < best[name][0]:
                        best[name] = (score, step, learned(module))
                full_best, matched_best = best["full_subconscious"], best["history_encoder_matched"]
                checkpoint = dict(schema=SCHEMA, task=task, steps=step, learned=full_best[2], history_learned=matched_best[2],
                                  best_step=full_best[1], history_best_step=matched_best[1], protocol=protocol)
                torch.save(checkpoint, output / "model.tmp")
                (output / "model.tmp").replace(output / "model.pt")
                torch.save(dict(schema=SCHEMA, step=step, current=learned(model), history_current=learned(matched),
                                optimizer=optimizer.state_dict(), random=random.get_state(),
                                torch_random=torch.get_rng_state(), best=best), output / "RESUME.tmp")
                (output / "RESUME.tmp").replace(resume_path)
    model.load_state_dict(best["full_subconscious"][2], strict=False)
    matched.load_state_dict(best["history_encoder_matched"][2], strict=False)
    final = evaluate(model.eval(), matched.eval(), packet["dev"], device)
    final.update(best_step=best["full_subconscious"][1], history_best_step=best["history_encoder_matched"][1])
    (output / "STAGE_A.json").write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("pusht", "fourroom"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Recompute Stage A from this directory's finalized weights")
    args = parser.parse_args()
    if not args.evaluate_only:
        run(args.task, args.data, args.output, args.device)
        return
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.75)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    packet = load_packet(args.data, args.task)
    model, matched, saved = load_checkpoint(args.task, args.output / "model.pt", args.device)
    final = evaluate(model, matched, packet["dev"], args.device)
    final.update(best_step=saved["best_step"], history_best_step=saved["history_best_step"],
                 reevaluation_device=args.device)
    result = args.output / "STAGE_A_MATCHED.json"
    result.write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
