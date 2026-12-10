"""Evaluate joint predictive reception on the archived AntMaze development menu."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from general_jepa.native_revision_data import PRESSURE, load_revision_data


ARCHIVE = PRESSURE.parent / "ant_joint_predictive_20261209"
TRUTH = ARCHIVE / "TRUE_PATHS.pt"
BASELINE = PRESSURE / "CROSSED_TRANSITION_ANT_PUBLISHED_VISUAL.json"
PACKET = PRESSURE / "NATIVE_REVISION_ANT_DATA.pt"
ANT_DATA = (PRESSURE.parents[2] / "runs/prbd_lewm_tension_20261130/ant_activity"
            / "original_goal_data")
ARMS = ("A", "N", "B", "C", "D", "D_star")
COMPARISONS = (("C", "B"), ("C", "D_star"), ("B", "N"), ("C", "A"), ("C", "published"))
PREPARATION_ARMS = ("root_u_reset", "preparation_goal_swap")
TRAINED_ARMS = ("B", "C", "D_star", *PREPARATION_ARMS)
TRAINED_COMPARISONS = (*COMPARISONS[:2], ("C", "root_u_reset"), ("C", "preparation_goal_swap"), ("C", "published"))
GROUP_SIZE = 2
STEP_SIZE = 0.05


def _menu_data(truth_path):
    truth = torch.load(truth_path, weights_only=True, map_location="cpu")
    trajectories = truth["true_latents"]
    if (trajectories.shape != (32, 8, 60, 384) or trajectories.dtype != torch.float32
            or not bool(trajectories.isfinite().all())):
        raise ValueError("Expected all 32×8 real Ant sensor paths through raw350")
    torch.testing.assert_close(truth["candidate_ids"], torch.arange(8), rtol=0, atol=0)
    torch.testing.assert_close(truth["raw_indices"], torch.arange(55, 351, 5), rtol=0, atol=0)
    roots = {(int(source), int(history)): i for i, (source, history) in enumerate(
        zip(truth["source_ids"], truth["history_ids"], strict=True))}
    goals = {int(goal): i for i, goal in enumerate(truth["goal_ids"])}
    archived_rows = json.loads(BASELINE.read_text(encoding="utf-8"))["decision_rows"]
    archived = {(row["source"], row["history"], row["goal"]): row for row in archived_rows}
    packet = load_revision_data(PACKET)
    if len(roots) != 32 or len(goals) != 4 or len(archived) != 122 or packet["task"] != "ant":
        raise ValueError("Unexpected identity set in the archived Ant development menu")
    menus = []
    for row in packet["dev"]:
        source, history, goal = row["source"], row["history"], row["goal_id"]
        root, goal_slot = roots[source, history], goals[goal]
        if bool(truth["settled"][root, goal_slot]) != row["goal_settled"]:
            raise ValueError("Truth cache and observed prefix disagree on prior goal attainment")
        expected = truth["future_success"][root, :, goal_slot]
        torch.testing.assert_close(row["goal_hit"], expected, rtol=0, atol=0)
        if row["goal_settled"]:
            continue
        reference = archived.pop((source, history, goal))
        if row["goal_hit"].tolist() != reference["truth"]:
            raise ValueError("Expected the same actual labels as the published baseline")
        if (row["history_latents"].shape != (11, 384) or row["history_actions"].shape != (10, 40)
                or row["candidate_actions"].shape != (8, 60, 40) or row["goal"].shape != (256,)):
            raise ValueError("Expected real raw0–50 receipts, eight control tapes and the original RGB goal")
        menus.append((row, root, reference))
    if archived or len(menus) != 122:
        raise ValueError("The joined Ant menu is incomplete")
    return menus, truth


def _tensor_batch(group, name, device):
    return torch.stack([row[name] for row, _, _ in group]).to(device)


def _public_facts(host, truth, menus):
    import h5py

    public_path = ANT_DATA / "activity_support_development/public.h5"
    goal_path = ANT_DATA / "goal_activity_learning.h5"
    with h5py.File(public_path, "r") as public, h5py.File(goal_path, "r") as goals:
        if not bool(public.attrs["complete"]):
            raise ValueError("Expected the complete public factual Ant prefix")
        goal_vectors = {int(goal): host.encode_visual_goal(goals[f"episodes/{int(goal)}/goal_rgb"][:][None])[0]
                        for goal in truth["goal_ids"]}
        root_rows = {root: row for row, root, _ in menus}
        prefixes, alignment = {}, {}
        for root, row in root_rows.items():
            source, history = row["source"], row["history"]
            track = public[f"episodes/{source}/{history}"]
            np.testing.assert_array_equal(track["raw_indices"][:11], np.arange(0, 51, 5))
            # Encode raw50 in the same one-image context used to verify the full physical replay.
            before, _ = host.encode_rgb(track["pixels"][:10], track["proprio"][:10])
            current, _ = host.encode_rgb(track["pixels"][10:11], track["proprio"][10:11])
            reference = truth["root_latents"][root].to(current)
            torch.testing.assert_close(current[0], reference, rtol=0, atol=0)
            prefixes[root] = torch.cat((before, current))
            packed = host.pack_actions(track["actions"][:10].reshape(1, 50, 8))[0]
            torch.testing.assert_close(packed.cpu(), row["history_actions"], rtol=0, atol=0)
            others = public[f"episodes/{source}"]
            raw_candidates = np.stack([others[str(int(k))]["actions"][10:].reshape(300, 8)
                                       for k in truth["candidate_ids"]])
            torch.testing.assert_close(host.pack_actions(raw_candidates).cpu(), row["candidate_actions"],
                                       rtol=0, atol=0)
            alignment[root] = dict(
                new_root_vs_verified_max_abs=(current[0] - reference).abs().max().item(),
                former_root_vs_verified_max_abs=(row["history_latents"][-1] - reference.cpu()).abs().max().item(),
                former_first_block_vs_verified_max_abs=(
                    row["actual_first"] - truth["true_latents"][root, :, 0]).abs().max().item(),
            )
    return prefixes, goal_vectors, alignment


def _rms(value):
    return value.flatten(1).square().mean(-1).sqrt()


def _arrival_goal_check(model, u, v, anchor, command, observed, goal, swapped_goal):
    residual = observed - v
    with torch.enable_grad():
        fixed = u.detach().requires_grad_(True)
        _, physical = model.proposals(fixed, anchor, command, goal)
        _, physical_swapped = model.proposals(fixed, anchor, command, swapped_goal)
        write, = torch.autograd.grad(physical, fixed, residual)
        write_swapped, = torch.autograd.grad(physical_swapped, fixed, residual)
    torch.testing.assert_close(physical, physical_swapped, rtol=0, atol=0)
    torch.testing.assert_close(write, write_swapped, rtol=0, atol=0)
    write = model.step_size * write
    first = (model.clamped_step(u, observed, anchor, command, goal)
             - model.clamped_step(u, v, anchor, command, goal))
    first_swapped = (model.clamped_step(u, observed, anchor, command, swapped_goal)
                     - model.clamped_step(u, v, anchor, command, swapped_goal))
    torch.testing.assert_close(first, write, rtol=0, atol=2e-6)
    torch.testing.assert_close(first_swapped, write, rtol=0, atol=2e-6)
    return dict(physical_max_abs=(physical - physical_swapped).abs().flatten(1).amax(-1).tolist(),
                explicit_write_max_abs=(write - model.step_size * write_swapped).abs().flatten(1).amax(-1).tolist(),
                finite_step_write_max_abs=(first - first_swapped).abs().flatten(1).amax(-1).tolist())


def _factual_prefix(model, sensors, commands, goal):
    state = model.initial(sensors[:, 0])
    for i in range(commands.shape[1] - 1):
        anchor, command = state[:, -1], commands[:, i]
        u, v = model.prior(state, command, goal)
        state = model.receive(u, v, anchor, command, goal, sensors[:, i + 1])
        torch.testing.assert_close(state[:, -1], sensors[:, i + 1], rtol=0, atol=0)
    return state


def _preparation_arms(model, sensors, commands, goal, swapped_goal, state, u, v):
    anchor, command, actual = state[:, -1], commands[:, -1], sensors[:, -1]
    prefixes = {
        "root_u_reset": model.initial(anchor),
        "preparation_goal_swap": _factual_prefix(model, sensors, commands, swapped_goal),
    }
    residual = actual - v
    full_write = model.evidence_step(u, anchor, command, residual)
    full = model.receive(u, v, anchor, command, goal, actual)
    controls = {}
    write_change = {}
    for arm, prefix in prefixes.items():
        torch.testing.assert_close(prefix[:, -1], anchor, rtol=0, atol=0)
        control_u, control_v = model.prior(prefix, command, goal)
        controls[arm] = model.receive(control_u, control_v, anchor, command, goal, actual)
        # Use C's one realized innovation for every state to isolate how preparation reads it.
        write = model.evidence_step(control_u, anchor, command, residual)
        write_change[arm] = _rms(full_write - write).tolist()
    return full, controls, _rms(full_write).tolist(), write_change


def _prefix_arms(model, sensors, commands, goal, swapped_goal, trained=False):
    # Complete factual history through raw45. The final receipt and its preparation are forked.
    state = _factual_prefix(model, sensors, commands, goal)
    anchor, command, actual = state[:, -1], commands[:, -1], sensors[:, -1]
    u, v = model.prior(state, command, goal)
    fixed_contract = _arrival_goal_check(model, u, v, anchor, command, actual, goal, swapped_goal)
    arms = model.assimilation_arms(u, v, anchor, command, goal, actual)
    swapped = model.assimilation_arms(u, v, anchor, command, swapped_goal, actual)
    if set(arms) != set(ARMS):
        raise ValueError("Expected exactly the six prespecified raw50 receipt interventions")
    for value in (*arms.values(), *swapped.values()):
        torch.testing.assert_close(value[:, -1], actual, rtol=0, atol=0)
    full, one = arms["C"], arms["B"]
    adapted = (full[:, :-1] - one[:, :-1]).flatten(1)
    background = (arms["D_star"][:, :-1] - one[:, :-1]).flatten(1)
    u_norm, background_norm = adapted.norm(dim=-1), background.norm(dim=-1)
    denominator = u_norm * background_norm
    angles = (adapted.mul(background).sum(-1) / denominator.clamp_min(
        torch.finfo(adapted.dtype).tiny)).clamp(-1, 1).acos()
    second_relation = arms["C"] - arms["D_star"]
    second_relation_swapped = swapped["C"] - swapped["D_star"]
    relation_goal_delta = _rms(second_relation - second_relation_swapped)
    state_diagnostics = [
        dict(innovation_rms=(actual[i] - v[i]).square().mean().sqrt().item(),
             second_write_l2=u_norm[i].item(), background_second_write_l2=background_norm[i].item(),
             second_write_angle_radians=angles[i].item() if denominator[i].item() > 0 else None,
             fixed_pre_state_goal={name: values[i] for name, values in fixed_contract.items()},
             second_relation_receipt_goal_delta_rms=relation_goal_delta[i].item(),
             state_difference_rms={f"{a}_vs_{b}": _rms(arms[a] - arms[b])[i].item()
                                   for a, b in COMPARISONS if b != "published"})
        for i in range(len(actual))
    ]
    names = ARMS
    if trained:
        full, controls, full_write, write_change = _preparation_arms(
            model, sensors, commands, goal, swapped_goal, state, u, v)
        torch.testing.assert_close(full, arms["C"], rtol=1e-5, atol=2e-6)
        arms.update(controls, C=full)
        names = TRAINED_ARMS
        state_change = {arm: _rms(full - controls[arm]).tolist() for arm in PREPARATION_ARMS}
        shared_anchor_difference = torch.stack([arms[arm][:, -1] - actual for arm in names]).abs().amax((0, 2))
        torch.testing.assert_close(shared_anchor_difference, torch.zeros_like(shared_anchor_difference), rtol=0, atol=0)
        for i, diagnostic in enumerate(state_diagnostics):
            diagnostic["fixed_c_residual_first_write_rms"] = full_write[i]
            diagnostic["fixed_c_residual_first_write_difference_rms"] = {
                arm: write_change[arm][i] for arm in PREPARATION_ARMS
            }
            diagnostic["state_difference_rms"].update({
                f"C_vs_{arm}": state_change[arm][i] for arm in PREPARATION_ARMS
            })
            diagnostic["shared_raw50_anchor_max_abs"] = shared_anchor_difference[i].item()
    return torch.stack([arms[name] for name in names], dim=1), state_diagnostics


def _visual_cost(paths, goal):
    difference = paths[..., :goal.shape[-1]].double() - goal.double()
    return difference.square().sum(-1).amin(-1)


def _paired(records, first, second):
    scored = [(row["selected_hit"][first], row["selected_hit"][second]) for row in records]
    return dict(wins=sum(a and not b for a, b in scored), losses=sum(b and not a for a, b in scored),
                ties=sum(a == b for a, b in scored),
                choices_changed=sum(row["chosen"][first] != row["chosen"][second] for row in records))


def _score_effect(scores, first, second, arms):
    effect = scores[arms.index(first)] - scores[arms.index(second)]
    shared = effect.mean()
    total = effect.square().mean()
    return dict(mean_centered_rms=(effect - shared).square().mean().sqrt().item(),
                common_energy_fraction=(shared.square() / total).item() if total.item() > 0 else None)


def _summarize(records, per_candidate, per_pair, arms, comparisons):
    panels = {
        "all": list(range(len(records))),
        "decisive": [i for i, r in enumerate(records) if any(r["truth"]) and not all(r["truth"])],
        "original_goal_decisive": [i for i, r in enumerate(records)
                                   if r["goal"] == r["source"] and any(r["truth"]) and not all(r["truth"])],
    }
    if len(panels["decisive"]) != 56 or len(panels["original_goal_decisive"]) != 21:
        raise ValueError("The 56 decisive and 21 original-goal menus must be preserved")
    for domain in ("decisive", "original_goal_decisive"):
        panel = panels[domain]
        for source in sorted({records[i]["source"] for i in panel}):
            panels[f"{domain}_source_{source}"] = [i for i in panel if records[i]["source"] == source]
    summary = {}
    for panel_name, indices in panels.items():
        panel = [records[i] for i in indices]
        oracle_is_possible = sum(any(row["truth"]) for row in panel)
        arm_results = {}
        for arm in (*arms, "published", "actual_path"):
            selected = sum(row["selected_hit"][arm] for row in panel)
            result = dict(chosen_success=selected, regret=(oracle_is_possible - selected) / len(panel))
            concordance = [row["pair_concordance"][arm] for row in panel if row["pair_concordance"][arm] is not None]
            result["mean_mixed_pair_concordance"] = sum(concordance) / len(concordance) if concordance else None
            if arm in arms:
                arm_index = arms.index(arm)
                result.update(
                    candidate_mse_by_horizon=per_candidate[indices, arm_index].mean((0, 1)).tolist(),
                    candidate_difference_mse_by_horizon=per_pair[indices, arm_index].mean((0, 1)).tolist(),
                )
            arm_results[arm] = result
        summary[panel_name] = dict(menus=len(panel), oracle_possible=oracle_is_possible, arms=arm_results,
                                   paired={f"{a}_vs_{b}": _paired(panel, a, b) for a, b in comparisons})
        if "root_u_reset" in arms:
            summary[panel_name]["median_fixed_c_residual_first_write_difference_rms"] = {
                arm: float(np.median([r["fixed_c_residual_first_write_difference_rms"][arm] for r in panel]))
                for arm in PREPARATION_ARMS
            }
    if (summary["decisive"]["arms"]["published"]["chosen_success"] != 18
            or summary["original_goal_decisive"]["arms"]["published"]["chosen_success"] != 8):
        raise ValueError("Published Ant control outcomes have changed")
    return summary


@torch.no_grad()
def evaluate(device, truth_path, checkpoint=None):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from general_jepa.stateful_jepa import JointPredictiveDynamics
    from general_jepa.train_native_revision import load_host

    start = time.perf_counter()
    torch.manual_seed(0)
    model = JointPredictiveDynamics(load_host("ant", device), visual_dim=256, step_size=STEP_SIZE)
    trained = checkpoint is not None
    if trained:
        from general_jepa.train_stateful_jepa import load_trainable

        load_trainable(model, checkpoint, "ant")
    model.eval().requires_grad_(False)
    menus, truth = _menu_data(truth_path)
    arms, comparisons = (TRAINED_ARMS, TRAINED_COMPARISONS) if trained else (ARMS, COMPARISONS)
    score_comparisons = TRAINED_COMPARISONS[:-1] if trained else COMPARISONS[:2]
    pairs = torch.triu_indices(8, 8, 1)
    left, right = pairs.to(device)
    records, candidate_errors, pair_errors, score_gaps = [], [], [], []
    with sdpa_kernel(SDPBackend.MATH):
        prefixes, goal_vectors, alignment = _public_facts(model.host, truth, menus)
        goal_order = sorted(goal_vectors)
        alternate = dict(zip(goal_order, goal_order[1:] + goal_order[:1], strict=True))
        for i in range(0, len(menus), GROUP_SIZE):
            group = menus[i:i + GROUP_SIZE]
            sensors = torch.stack([prefixes[root] for _, root, _ in group])
            commands = _tensor_batch(group, "history_actions", device)
            goal = torch.stack([goal_vectors[row["goal_id"]] for row, _, _ in group])
            candidates = _tensor_batch(group, "candidate_actions", device)
            swapped_goal = torch.stack([goal_vectors[alternate[row["goal_id"]]] for row, _, _ in group])
            root_states, diagnostics = _prefix_arms(model, sensors, commands, goal, swapped_goal, trained=trained)
            factor = len(arms)
            forecasts = model.rollout(root_states.flatten(0, 1), candidates.repeat_interleave(factor, 0),
                                      goal.repeat_interleave(factor, 0))
            forecasts = forecasts.reshape(len(group), factor, 8, 60, 384)
            if not bool(torch.isfinite(forecasts).all()):
                raise FloatingPointError("The joint predictor produced a nonfinite sealed forecast")

            # Future true trajectories appear only on this evaluator side.
            actual = truth["true_latents"][[root for _, root, _ in group]].to(device)
            residual = (forecasts - actual[:, None]).double()
            candidate_errors.append(residual.square().mean(-1).cpu())
            pair_errors.append((residual[:, :, left] - residual[:, :, right]).square().mean(-1).cpu())
            cost = _visual_cost(forecasts, goal[:, None, None, None])
            true_cost = _visual_cost(actual, goal[:, None, None])
            score_gaps.append((cost[:, :, left] - cost[:, :, right]).cpu())

            for j, ((row, _, ref), diagnostic) in enumerate(zip(group, diagnostics, strict=True)):
                labels = row["goal_hit"].tolist()
                costs = {arm: cost[j, k].tolist() for k, arm in enumerate(arms)}
                costs["published"] = [-score for score in ref["scores"]["nominal"]]
                costs["actual_path"] = true_cost[j].tolist()
                chosen = {arm: min(range(8), key=values.__getitem__) for arm, values in costs.items()}
                agreement = {}
                for arm, values in costs.items():
                    signed = [values[b] - values[a] for a in range(8) if labels[a]
                              for b in range(8) if not labels[b]]
                    agreement[arm] = (sum(1 if d > 0 else .5 if d == 0 else 0 for d in signed) /
                                      len(signed) if signed else None)
                records.append(dict(source=row["source"], history=row["history"], goal=row["goal_id"],
                                    truth=labels, costs=costs, chosen=chosen,
                                    receipt_goal_swap=alternate[row["goal_id"]],
                                    selected_hit={a: bool(labels[k]) for a, k in chosen.items()},
                                    score_effect={
                                        f"{a}_vs_{b}": _score_effect(cost[j], a, b, arms) for a, b in score_comparisons
                                    }, pair_concordance=agreement, **diagnostic))
                if trained:
                    records[-1]["preparation_goal_swap"] = alternate[row["goal_id"]]
            if len(records) % 16 == 0 or len(records) == len(menus):
                print(json.dumps(dict(scored_menus=len(records), seconds=time.perf_counter() - start)), flush=True)

    per_candidate, per_pair = torch.cat(candidate_errors), torch.cat(pair_errors)
    report = dict(device=device, seed=0, step_size=STEP_SIZE, scored_menus=len(records), query_raw=50,
                  deadline_raw=350, seconds=time.perf_counter() - start, true_paths=str(truth_path),
                  baseline=str(BASELINE), prefix_encoding_alignment=alignment,
                  panels=_summarize(records, per_candidate, per_pair, arms, comparisons), rows=records)
    if trained:
        report.update(checkpoint=str(checkpoint), preparation_intervention_raw=45,
                      shared_raw50_anchor_max_abs=max(row["shared_raw50_anchor_max_abs"] for row in records))
    raw = dict(arms=list(arms), menu_ids=torch.tensor([[r["source"], r["history"], r["goal"]] for r in records]),
               candidate_ids=truth["candidate_ids"], raw_indices=truth["raw_indices"], pair_indices=pairs,
               physical_mse_per_candidate=per_candidate, physical_difference_mse_per_pair=per_pair,
               goal_cost_gap_per_pair=torch.cat(score_gaps))
    return report, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--truth", type=Path, default=TRUTH)
    parser.add_argument("--checkpoint", type=Path, help="evaluate a finalized joint_predictive Ant checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75)
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.checkpoint is not None and not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    report, raw = evaluate(args.device, args.truth, args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(raw, args.output / "RAW_METRICS.pt")
    (args.output / "REPORT.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({name: report[name] for name in ("scored_menus", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
