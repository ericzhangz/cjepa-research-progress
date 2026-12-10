"""Measure action-relative residuals and the task impact of replacing the first block."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from audit_native_innovation import HERE, ROOT, fact_contexts, _native_module


@dataclass
class CrossedTransitions:
    source: int
    split: str
    context: object
    commands: torch.Tensor
    nominal: torch.Tensor
    actual: torch.Tensor
    innovation: torch.Tensor
    corrections: dict


def crossed_transitions(host, source, split, states, received, commands, actual, history_size):
    context, prior = fact_contexts(host, states, received, history_size)
    prior_context = type(context)(states[:, -history_size-1:-1],
                                  received[:, -history_size:-1], history_size)
    histories, menu = states.shape[0], commands.shape[0]
    next_actions = commands[:, 0].repeat(histories, 1)
    nominal = context.repeat_interleave(menu).prior(next_actions, host.predict).reshape_as(actual)
    preceding_reference = prior_context.prior(received[:, -2], host.predict)
    current_reference = context.prior(received[:, -1], host.predict)
    innovation = (context.current-prior.current).double()
    corrections = {}
    for name, previous, subsequent in (
        ("displacement", prior.current-states[:, -2], nominal-context.current[:, None]),
        ("action_contrast", prior.current-preceding_reference, nominal-current_reference[:, None]),
    ):
        cosine = (F.normalize(previous.double())[:, None] * F.normalize(subsequent.double(), dim=-1)).sum(-1)
        corrections[name] = innovation[:, None] * cosine[..., None]
    return CrossedTransitions(source, split, context, commands, nominal, actual, innovation, corrections)


def physical_score(batch):
    residual = (batch.actual-batch.nominal).double()
    relative = residual-residual.mean(1, keepdim=True)
    count = batch.innovation.square().sum(-1).clamp_min(torch.finfo(relative.dtype).tiny)
    projection = ((relative*batch.innovation[:, None]).sum(-1).square()/count[:, None]).mean(1)
    row = dict(source=batch.source, split=batch.split,
               nominal_absolute=residual.square().mean((1, 2)).tolist(),
               nominal_relative=relative.square().mean((1, 2)).tolist(),
               relative_oracle_energy=(projection / relative.shape[-1]).tolist())
    for name, full in batch.corrections.items():
        centered = full-full.mean(1, keepdim=True)
        row[name] = dict(
            relative_inner=(centered*relative).mean((1, 2)).tolist(),
            relative_energy=centered.square().mean((1, 2)).tolist(),
            absolute_inner=(full*residual).mean((1, 2)).tolist(),
            absolute_energy=full.square().mean((1, 2)).tolist(),
        )
    return row


def summarize_physical(rows, alpha):
    result = {}
    for split in sorted({row["split"] for row in rows}):
        panel = [row for row in rows if row["split"] == split]
        macro = lambda f: float(np.mean([np.mean(f(row)) for row in panel]))
        quantities = dict(sources=len(panel), histories=sum(len(row["nominal_relative"]) for row in panel),
                          nominal_relative=macro(lambda row: row["nominal_relative"]),
                          nominal_absolute=macro(lambda row: row["nominal_absolute"]),
                          relative_oracle_energy=macro(lambda row: row["relative_oracle_energy"]))
        for key in ("displacement", "action_contrast"):
            diagnostics = {}
            for scope in ("absolute", "relative"):
                inner = macro(lambda row: row[key][f"{scope}_inner"])
                energy = macro(lambda row: row[key][f"{scope}_energy"])
                diagnostics[scope] = dict(
                    inner=inner, energy=energy, unit=quantities[f"nominal_{scope}"]-2*inner+energy,
                    fitted=quantities[f"nominal_{scope}"]-2*alpha[key]*inner+alpha[key]**2*energy)
            quantities[key] = diagnostics
        result[split] = quantities
    return result


def first_block_paths(host, batch, amount, *, with_root=False):
    branches = batch.context.repeat_interleave(len(batch.commands))
    commands = batch.commands.repeat(len(batch.nominal), 1, 1)
    menu_shape = batch.nominal.shape[:2]
    shape = (*menu_shape, commands.shape[1] + int(with_root), batch.nominal.shape[-1])
    result = {}
    for name, endpoints in (
        ("nominal", batch.nominal),
        ("response", batch.nominal + (amount*batch.corrections["action_contrast"]).to(batch.nominal)),
        ("actual_first", batch.actual),
    ):
        first = endpoints.flatten(0, 1)
        if name == "response" and amount == 0:
            result[name] = result["nominal"]
            continue
        updated = branches.commit(commands[:, 0], first)
        subsequent = updated.rollout(commands[:, 1:], host.predict)
        prefix = [branches.current[:, None], first[:, None]] if with_root else [first[:, None]]
        result[name] = torch.cat((*prefix, subsequent), 1).reshape(shape)
    return result


def image_scores(task):
    from audit_supported_response import GAINS, PREFIX
    from general_jepa.scoring import euclidean_values, path_cost

    host = _native_module("gile_lewm").make_host(task, "cpu")
    folder = HERE / task
    reference = json.loads((folder / "SUPPORTED_RESPONSE_AUDIT.json").read_text(encoding="utf-8"))
    archived = {
        (row["source"], tuple(round(value, 3) for value in row["gain"])): row
        for row in reference["rows"] if row["complete"]
    }
    physical, decisions = [], []
    boundary = PREFIX + 1
    with np.load(folder / "DIRECTIONAL_EXECUTION_BRANCHES.npz") as data:
        for i, source in enumerate(data["source_ids"]):
            source = int(source)
            goal = host.encode_rgb(data["goal_rgb"][i:i+1])
            actions = host.pack_actions(data["commands"][i])
            for j, regime in enumerate(GAINS):
                if not data["valid"][i, j].all():
                    raise ValueError("Expected complete benchmark crossed outcomes")
                rgb = data["rgb"][i, j]
                np.testing.assert_array_equal(rgb[0, :boundary], rgb[1, :boundary])
                torch.testing.assert_close(actions[0, :PREFIX], actions[1, :PREFIX], atol=0, rtol=0)
                gain = tuple(round(float(g), 3) for g in regime)
                batch = crossed_transitions(host, source, str(gain), host.encode_rgb(rgb[0, :boundary])[None],
                                            actions[:1, :PREFIX], actions[:, PREFIX:],
                                            host.encode_rgb(rgb[:, boundary])[None], host.history_length)
                physical.append(physical_score(batch))
                paths = first_block_paths(host, batch, 1.)
                scores = {a: (-path_cost(euclidean_values(path[0], goal))).tolist()
                          for a, path in paths.items()}
                ref = archived[source, gain]
                np.testing.assert_allclose(scores["nominal"], -np.asarray(ref["arms"]["nominal"]["predicted_costs"]),
                                           rtol=1e-5, atol=2e-4)
                decisions.append(dict(source=source, condition=str(gain),
                                      truth=(-np.asarray(ref["actual_costs"])).tolist(), scores=scores))
    return physical, dict(displacement=1., action_contrast=1.), decisions


def ant_menus(host, split):
    import h5py

    folder = "activity_support" if split == "fit" else "activity_support_development"
    source_dir = ROOT / "runs/prbd_lewm_tension_20261130/ant_activity/original_goal_data" / folder
    panel = source_dir / "crossed_raw50"
    protocol = json.loads((panel / "protocol.json").read_text(encoding="utf-8"))
    histories, candidates = protocol["histories"], protocol["candidates"]
    root = protocol["query_raw"] // 5
    with (h5py.File(source_dir / "public.h5", "r") as public,
          h5py.File(panel / "raw55_observations.h5", "r") as output):
        if not output.attrs["complete"] or output.attrs["observation_raw"] != 5*(root+1):
            raise ValueError("Expected verified same-root first-block observations")
        np.testing.assert_array_equal(output["histories"][:], histories)
        np.testing.assert_array_equal(output["candidates"][:], candidates)
        for source in protocol["source_episodes"]:
            group = public[f"episodes/{source}"]
            records = [group[str(hist)] for hist in histories]
            rgb, proprio, prefix = (
                np.stack([track[key][lo:hi] for track in records])
                for key, lo, hi in (("pixels", root-1, root+1), ("proprio", root-1, root+1),
                                    ("actions", root-2, root))
            )
            latent, _ = host.encode_rgb(rgb.reshape(-1, 64, 64, 3), proprio.reshape(-1, 27))
            tails = np.stack([group[str(c)]["actions"][root:].reshape(-1, 8) for c in candidates])
            first = output[f"episodes/{source}"]
            endpoint, _ = host.encode_rgb(first["pixels"][:].reshape(-1, 64, 64, 3),
                                         first["proprio"][:].reshape(-1, 27))
            yield crossed_transitions(host, source, split, latent.reshape(len(histories), 2, -1),
                                      host.pack_actions(prefix.reshape(len(histories), 10, 8)),
                                      host.pack_actions(tails), endpoint.reshape(len(histories), len(candidates), -1), 1)


def native_visual_distance(path, goal):
    return (path[..., :goal.shape[-1]].double() - goal.double()).square().sum(-1)


def published_ant_visual_scores(observed_path, device):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from general_jepa.native_revision_data import load_revision_data

    runtime = ROOT / "runs/prbd_lewm_tension_20261130/ant_activity"
    sys.path.insert(0, str(runtime))
    from ant_host import AntHost

    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75)
    host = AntHost(device)
    if host.entry_adapter is not None or not isinstance(host.model.encoder.projector, torch.nn.Identity):
        raise ValueError("Expected the published Ant host and its native visual coordinates")
    archive_rows = json.loads(observed_path.read_text(encoding="utf-8"))["decision_rows"]
    observed = {(row["source"], row["history"], row["goal"]): row for row in archive_rows}
    packet = load_revision_data(HERE / "NATIVE_REVISION_ANT_DATA.pt")
    if packet["task"] != "ant" or packet["meta"]["history_size"] != 1:
        raise ValueError("Expected the published Ant development menus and one-token context")
    context_type = _native_module("lewm_context").LatentContext

    decisions, distances = [], {}
    with sdpa_kernel(SDPBackend.MATH):
        for row in packet["dev"]:
            if row["goal_settled"]:
                continue
            source, history, goal_id = row["source"], row["history"], row["goal_id"]
            truth = row["goal_hit"].tolist()
            archived = observed[source, history, goal_id]
            if truth != archived["truth"]:
                raise ValueError("Published and previously scored menus must use the same actual outcomes")
            if (source, history) not in distances:
                actions = row["candidate_actions"].to(device)
                if actions.shape[:-1] != (8, 60):
                    raise ValueError("Expected eight real control tapes through raw350")
                root = row["history_latents"][-1:].to(device)
                branch = context_type.start(root, 1).repeat_interleave(len(actions))
                nominal = branch.rollout(actions, host.predict)
                first = row["actual_first"].to(device)
                corrected = branch.commit(actions[:, 0], first)
                actual_first = torch.cat((first[:, None], corrected.rollout(actions[:, 1:], host.predict)), dim=1)
                distances[source, history] = (nominal.cpu(), actual_first.cpu())
            nominal, actual_first = distances[source, history]
            goal = row["goal"]
            scores = dict(nominal=-native_visual_distance(nominal, goal).amin(-1),
                          actual_first=-native_visual_distance(actual_first, goal).amin(-1))
            decisions.append(dict(source=source, history=history, goal=goal_id, condition="H60", truth=truth,
                                  scores={**{name: score.tolist() for name, score in scores.items()},
                                          "actual_tail": archived["scores"]["observed_native_visual"]}))
    if len(decisions) != len(observed) or len(observed) != len(archive_rows):
        raise ValueError("Expected every archived unsettled Ant menu exactly once")
    return decisions


def paired_token_choices(rows):
    domains = {"all": rows, "original": [row for row in rows if row["source"] == row["goal"]]}
    summary = {}
    for domain, panel in domains.items():
        decisive = [row for row in panel if any(row["truth"]) and not all(row["truth"])]
        comparisons = {}
        for first, second in (("token_full", "nominal"), ("token_receipt_goal_swap", "nominal"),
                              ("token_full", "token_receipt_goal_swap"), ("token_full", "actual_tail")):
            differences, changed = [], 0
            for row in decisive:
                choice = row["choices"]
                hits = row["selected_hits"]
                changed += int(choice[first] != choice[second])
                differences.append(int(hits[first]) - int(hits[second]))
            comparisons[f"{first}_vs_{second}"] = dict(
                wins=differences.count(1), losses=differences.count(-1),
                tied_outcomes=differences.count(0), choices_changed=changed)
        summary[domain] = comparisons
    return summary


@torch.no_grad()
def stateful_ant_visual_scores(device, checkpoint=None, memory_tokens=None):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from general_jepa.native_revision_data import load_revision_data
    from general_jepa.stateful_jepa import StatefulJEPA
    from general_jepa.train_stateful_jepa import factual_state, load_trainable
    from general_jepa.train_native_revision import load_host

    start = time.perf_counter()
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75)
    if memory_tokens is None:
        memory_tokens = (int(torch.load(checkpoint, weights_only=True, map_location="cpu")["memory_tokens"])
                         if checkpoint is not None else 2)
    torch.manual_seed(0)
    model = StatefulJEPA(load_host("ant", device), visual_dim=256, memory_tokens=memory_tokens).eval()
    if not isinstance(model.host.model.encoder.projector, torch.nn.Identity):
        raise ValueError("Expected the exact 256 visual coordinates within the fused Ant encoding")
    if checkpoint is not None:
        load_trainable(model, checkpoint, "ant")
    model.requires_grad_(False)

    baseline = HERE / "CROSSED_TRANSITION_ANT_PUBLISHED_VISUAL.json"
    published = json.loads(baseline.read_text(encoding="utf-8"))["decision_rows"]
    reference = {(row["source"], row["history"], row["goal"]): row for row in published}
    packet = load_revision_data(HERE / "NATIVE_REVISION_ANT_DATA.pt")
    rows = [row for row in packet["dev"] if not row["goal_settled"]]
    if len(reference) != len(published) or len(rows) != len(reference) or len(rows) != 122:
        raise ValueError("Expected the 122 distinct archived and unsettled Ant development menus")
    if packet["task"] != "ant" or {(r["source"], r["history"], r["goal_id"]) for r in rows} != set(reference):
        raise ValueError("Expected exactly the published Ant development menu IDs")
    goal_vectors = {row["goal_id"]: row["goal"].to(device) for row in packet["dev"]}
    goal_order = sorted(goal_vectors)
    alternate = dict(zip(goal_order, goal_order[1:] + goal_order[:1], strict=True))
    decisions = []
    with sdpa_kernel(SDPBackend.MATH):
        for i in range(0, len(rows), 4):
            group = [{name: row[name].to(device) for name in (
                "history_latents", "history_actions", "candidate_actions", "goal",
            )} for row in rows[i:i + 4]]
            roots, goals, candidates = [], [], []
            for raw, row in zip(rows[i:i + 4], group, strict=True):
                if row["candidate_actions"].shape != (8, 60, model.action_dim):
                    raise ValueError("Expected eight sealed Ant control tapes until raw350")
                donor = goal_vectors[alternate[raw["goal_id"]]]
                fact, swap = factual_state(model, row), factual_state(model, row, receipt_goal=donor)
                sensor = row["history_latents"][-1:]
                torch.testing.assert_close(fact[:, -1], sensor, rtol=0, atol=0)
                torch.testing.assert_close(swap[:, -1], sensor, rtol=0, atol=0)
                roots.extend((fact, swap))
                goals.extend((row["goal"], row["goal"]))
                candidates.extend((row["candidate_actions"], row["candidate_actions"]))
            goals = torch.stack(goals)
            forecast = model.rollout(torch.cat(roots), torch.stack(candidates), goals)
            if not bool(torch.isfinite(forecast).all()):
                raise FloatingPointError("Token trajectory contains nonfinite values")
            scores = -native_visual_distance(forecast, goals[:, None, None]).amin(-1)
            for j, raw in enumerate(rows[i:i + 4]):
                menu = reference[raw["source"], raw["history"], raw["goal_id"]]
                truth = raw["goal_hit"].tolist()
                if truth != menu["truth"]:
                    raise ValueError("Token and published nominees must share the same actual outcomes")
                arms = dict(menu["scores"], token_full=scores[2 * j].tolist(),
                            token_receipt_goal_swap=scores[2 * j + 1].tolist())
                selected = {name: int(np.argmax(score)) for name, score in arms.items()}
                delta = (forecast[2 * j] - forecast[2 * j + 1]).square().mean().sqrt()
                decisions.append(dict(menu, scores=arms, choices=selected, receipt_goal_swap=alternate[raw["goal_id"]],
                                      selected_hits={name: bool(truth[c]) for name, c in selected.items()},
                                      receipt_state_delta_rms=(roots[2 * j] - roots[2 * j + 1]).square().mean().sqrt().item(),
                                      forecast_delta_rms=delta.item()))
            if len(decisions) % 32 == 0 or len(decisions) == len(rows):
                print(json.dumps(dict(scored_menus=len(decisions), seconds=time.perf_counter() - start)), flush=True)
    summary = summarize_decisions(decisions)
    for group, expected in (("all", (56, 18)), ("original", (21, 8))):
        result = summary["H60"][group]
        if (result["menus"], result["arms"]["nominal"]["chosen_best"]) != expected:
            raise ValueError("Published Ant success baseline or fixed-menu eligibility has changed")
    return dict(predictor="stateful_ant_token", checkpoint=str(checkpoint) if checkpoint is not None else None,
                baseline=str(baseline.relative_to(ROOT)), seed=0, device=device, memory_tokens=memory_tokens,
                aggregation="min_visual_squared_distance", receipt_goal_donor=alternate,
                query_raw=50, deadline_raw=350, seconds=time.perf_counter() - start,
                decisions=summary, paired=paired_token_choices(decisions), decision_rows=decisions)


def ant_scores(observed_path=None):
    import h5py
    from torch.nn.attention import SDPBackend, sdpa_kernel

    runtime = ROOT / "runs/prbd_lewm_tension_20261130/ant_activity"
    sys.path.insert(0, str(runtime))
    from learn_first_arrival import read
    from learn_matched_reception import SEALED_OUT, make_training_pilot

    pilot = make_training_pilot("cpu").requires_grad_(False)
    observed = {}
    if observed_path is not None:
        if not isinstance(pilot.host.model.encoder.projector, torch.nn.Identity):
            raise ValueError("Expected exact visual coordinates in the published Ant fusion")
        archive_rows = json.loads(observed_path.read_text(encoding="utf-8"))["decision_rows"]
        observed = {(row["source"], row["history"], row["goal"]): row for row in archive_rows}
        if len(observed) != len(archive_rows):
            raise ValueError("Duplicate menus in the complete real rollout archive")
    checkpoint = torch.load(SEALED_OUT / "goal_at_receipt.pt", weights_only=True, map_location="cpu")
    pilot.host.entry_adapter.load_state_dict(checkpoint["entry"])
    archive = runtime / "original_goal_data"
    head_path = archive / "activity_support/crossed_raw50/conditional_head_fit_fixed_goal_offset/head60.pt"
    pilot.first_arrival_head.load_state_dict(torch.load(head_path, weights_only=True, map_location="cpu"))
    file = archive / "activity_support_development/crossed_raw50/calibrated_native_scores_fixed_goal_offset.json"
    old = json.loads(file.read_text(encoding="utf-8"))["rows"]
    physical, decisions = [], []
    with sdpa_kernel(SDPBackend.MATH), h5py.File(archive / "goal_activity_learning.h5", "r") as data:
        physical.extend(physical_score(batch) for batch in ant_menus(pilot.host, "fit"))
        fit = summarize_physical(physical, dict(displacement=1., action_contrast=1.))["fit"]
        moments = {name: fit[name]["relative"] for name in ("displacement", "action_contrast")}
        alpha = {name: float(np.clip(m["inner"]/m["energy"], 0., 1.)) if m["energy"] else 0.
                 for name, m in moments.items()}
        for batch in ant_menus(pilot.host, "dev"):
            physical.append(physical_score(batch))
            paths = first_block_paths(pilot.host, batch, alpha["action_contrast"], with_root=True)
            goal_ids = sorted({r["goal"] for r in old if r["episode"] == batch.source})
            goals = {g: pilot.host.encode_visual_goal(data[f"episodes/{g}/goal_rgb"][:][None]) for g in goal_ids}
            for row in old:
                if row["episode"] != batch.source or row["settled"]:
                    continue
                scores, visual = {}, {}
                factual = observed.get((batch.source, row["history"], row["goal"]))
                goal = goals[row["goal"]]
                for arm, path in paths.items():
                    history_path = path[row["history"]:row["history"]+1]
                    dist = read(pilot.first_arrival_head, history_path, dict(goal=goal), 10)
                    scores[arm] = (-F.logsigmoid(-dist.logits[0, :, 1:].double())).sum(-1).tolist()
                    if factual is not None:
                        visual[arm] = native_visual_distance(history_path[0, :, 1:], goal).amin(-1).neg().tolist()
                ref = row["cumulative_hazard_by_head"]["h60"]["ordinary_fact"][1]
                np.testing.assert_allclose(scores["nominal"], ref, rtol=2e-4, atol=2e-4)
                decision = dict(source=batch.source, condition="H60", history=row["history"],
                                goal=row["goal"], truth=row["outcomes"][1], scores=scores)
                if observed_path is not None:
                    if factual is None or factual["truth"] != decision["truth"]:
                        raise ValueError("Forecast and real trajectory need the same physical menu and truth")
                    visual["actual_tail"] = factual["scores"]["observed_native_visual"]
                    decision["native_visual_scores"] = visual
                decisions.append(decision)
    if observed_path is not None and len(observed) != len(decisions):
        raise ValueError("Expected the same collection of unsettled menus")
    return physical, alpha, decisions


def summarize_decisions(rows):
    result = {}
    for name in sorted({row["condition"] for row in rows}):
        panel = [row for row in rows if row["condition"] == name and np.ptp(np.asarray(row["truth"], float))]
        groups = {"all": panel}
        if "goal" in panel[0]:
            groups["original"] = [row for row in panel if row["goal"] == row["source"]]
        result[name] = {}
        for label, cases in groups.items():
            summary = dict(sources=len({row["source"] for row in cases}), menus=len(cases), arms={})
            for arm in cases[0]["scores"]:
                regrets, flips, agreement = {}, 0, []
                for case in cases:
                    score = np.asarray(case["scores"][arm])
                    truth = np.asarray(case["truth"])
                    choice = score.argmax()
                    flips += int(choice != np.argmax(case["scores"]["nominal"]))
                    regrets.setdefault(case["source"], []).append(max(case["truth"])-case["truth"][choice])
                    pair = (score[:, None] - score[None, :])[truth[:, None] > truth[None, :]]
                    agreement.append(np.mean((pair > 0) + 0.5 * (pair == 0)))
                summary["arms"][arm] = dict(
                    chosen_best=sum(v == 0 for source in regrets.values() for v in source),
                    changed=flips, regret=float(np.mean([np.mean(source) for source in regrets.values()])),
                    pair_concordance=float(np.mean(agreement)))
            result[name][label] = summary
    return result


def summarize_goal_geometry(rows):
    result = {}
    groups = {
        "all": rows,
        "original": [row for row in rows if row["source"] == row["goal"]],
    }
    for name, cases in groups.items():
        hit = np.asarray([row["truth"] for row in cases], dtype=bool)
        block_hit = np.asarray([row["block_hit"] for row in cases], dtype=bool)
        result[name] = dict(menus=len(cases), raw_hits=int(hit.sum()), block_hits=int(block_hit.sum()),
                            raw_discriminable=int((hit.any(1) & ~hit.all(1)).sum()),
                            block_discriminable=int((block_hit.any(1) & ~block_hit.all(1)).sum()))
        for arm in ("nominal", "actual_tail", "observed_native_visual", "observed_position"):
            chosen, agreement = [], []
            for row, truth in zip(cases, hit):
                if not truth.any() or truth.all():
                    continue
                score = np.asarray(row["scores"][arm])
                chosen.append(bool(truth[score.argmax()]))
                pair = score[truth, None] - score[None, ~truth]
                agreement.append(np.mean((pair > 0) + 0.5 * (pair == 0)))
            result[name][arm] = dict(chosen_hits=sum(chosen), pair_concordance=float(np.mean(agreement)))
    return result


def ant_observed_scores(device):
    """Replay and score every real crossed tail without persisting rendered frames."""
    import h5py
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from general_jepa.ant_joint_truth import ANT_ARCHIVE, ANT_RUNTIME, replay_ant_truth

    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path.insert(0, str(ANT_RUNTIME))
    from collect_activity_support import STRIDE
    from learn_first_arrival import read
    from learn_matched_reception import make_training_pilot

    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75)
    pilot = make_training_pilot(device).requires_grad_(False)
    head_path = ANT_ARCHIVE / "activity_support/crossed_raw50/conditional_head_fit_fixed_goal_offset/head60.pt"
    pilot.first_arrival_head.cpu().load_state_dict(torch.load(head_path, weights_only=True, map_location="cpu"))
    truth = replay_ant_truth(pilot.host)
    panel = ANT_ARCHIVE / "activity_support_development/crossed_raw50"
    previous = json.loads((HERE / "CROSSED_TRANSITION_ANT.json").read_text(encoding="utf-8"))
    query = truth["provenance"]["query_raw"]
    scored = []
    with (h5py.File(panel / "labels.h5", "r") as labels,
          h5py.File(ANT_ARCHIVE / "goal_activity_learning.h5", "r") as data,
          sdpa_kernel(SDPBackend.MATH)):
        goals = {g: pilot.host.encode_visual_goal(data[f"episodes/{g}/goal_rgb"][:][None]).cpu()
                 for g in truth["goal_ids"].tolist()}
        goal_positions = {g: data[f"episodes/{g}/goal_xy"][:] for g in goals}
        for i, (source, history) in enumerate(zip(truth["source_ids"].tolist(), truth["history_ids"].tolist())):
            future = truth["true_latents"][i]
            root = truth["root_latents"][i].expand(len(future), 1, -1)
            observed = torch.cat((root, future), dim=1)[None]
            raw_xy = labels[f"episodes/{source}/raw_tail_xy"][history, :, 1:]
            for row in previous["decision_rows"]:
                if row["source"] != source or row["history"] != history:
                    continue
                dist = read(pilot.first_arrival_head, observed, dict(goal=goals[row["goal"]]), query//STRIDE)
                scores = (-F.logsigmoid(-dist.logits[0, :, 1:].double())).sum(-1).tolist()
                visual_dist = native_visual_distance(future, goals[row["goal"]])
                distance = np.linalg.norm(raw_xy - goal_positions[row["goal"]], axis=-1)
                np.testing.assert_array_equal((distance <= 1.).any(-1), row["truth"])
                block_distance = distance[:, STRIDE-1::STRIDE]
                block_hit = (block_distance <= 1.).any(-1)
                scored.append(dict(row, block_hit=block_hit.tolist(), visual_distances=visual_dist.tolist(),
                                   scores={**row["scores"], "actual_tail": scores,
                                           "observed_native_visual": (-visual_dist.amin(-1)).tolist(),
                                           "observed_position": (-block_distance.min(-1)).tolist()}))
    if len(scored) != len(previous["decision_rows"]):
        raise ValueError("Expected every archived decision menu")
    return dict(verified_full_paths=truth["provenance"]["verified_full_paths"], encoder_device=device,
                diagonal_rgb=truth["provenance"]["diagonal_rgb"],
                decisions=summarize_decisions(scored), geometry=summarize_goal_geometry(scored),
                decision_rows=scored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("pusht", "fourroom", "ant"))
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-observed", action="store_true")
    parser.add_argument("--observed-geometry", type=Path)
    mode.add_argument("--published-visual", action="store_true",
                      help="score published Ant host rollouts without any learned adapter or hazard readout")
    mode.add_argument("--stateful-token", action="store_true",
                      help="score Ant token forecasts with full or swapped receipt goals on the matched holdout")
    parser.add_argument("--checkpoint", type=Path, help="load trained Ant token tensors for --stateful-token")
    parser.add_argument("--memory-tokens", type=int, choices=(2, 3),
                        help="number of memory tokens for --stateful-token, inferred from checkpoint by default")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ant_mode = args.full_observed or args.published_visual or args.stateful_token
    if ant_mode and args.task != "ant":
        parser.error("The selected mode uses the verified AntMaze development crossing")
    if args.device != "cpu" and not ant_mode:
        parser.error("--device applies to the three AntMaze evaluation modes")
    if args.observed_geometry is not None and (args.task != "ant" or args.full_observed or args.stateful_token):
        parser.error("--observed-geometry pairs the AntMaze forecast with an archived real rollout")
    if (args.checkpoint is not None or args.memory_tokens is not None) and not args.stateful_token:
        parser.error("--checkpoint and --memory-tokens apply only to --stateful-token")
    if args.stateful_token:
        result = stateful_ant_visual_scores(args.device, args.checkpoint, args.memory_tokens)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        print(json.dumps(dict(decisions=result["decisions"], paired=result["paired"]), indent=2), flush=True)
        return
    if args.published_visual:
        if args.observed_geometry is None:
            parser.error("--published-visual needs the matched complete real geometry archive")
        with torch.no_grad():
            decisions = published_ant_visual_scores(args.observed_geometry, args.device)
        summary = summarize_decisions(decisions)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(dict(predictor="published_ant_lewm_no_adapter", aggregation="min_visual_squared_distance",
                            query_raw=50, deadline_raw=350, decisions=summary, decision_rows=decisions),
                      stream, indent=2, allow_nan=False)
        print(json.dumps(summary, indent=2), flush=True)
        return
    if args.full_observed:
        with torch.no_grad():
            observed = ant_observed_scores(args.device)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(observed, stream, indent=2, allow_nan=False)
        print(json.dumps(observed["geometry"], indent=2))
        return
    with torch.no_grad():
        rows, alpha, decision_rows = (
            ant_scores(args.observed_geometry) if args.task == "ant" else image_scores(args.task))
    table = dict(alpha=alpha, physical=summarize_physical(rows, alpha),
                 decisions=summarize_decisions(decision_rows))
    if args.observed_geometry is not None:
        table["native_visual_decisions"] = summarize_decisions(
            [dict(row, scores=row["native_visual_scores"]) for row in decision_rows])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(**table, physical_rows=rows, decision_rows=decision_rows), stream, indent=2, allow_nan=False)
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
