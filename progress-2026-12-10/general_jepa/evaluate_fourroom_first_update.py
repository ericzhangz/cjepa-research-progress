"""Evaluate the first FourRoom update on archived decisions and paired actual activities."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.fourroom_activity_tree_data import SPLIT, TASK_PACK
from general_jepa.fourroom_full_activity import mixed_probabilities
from general_jepa.full_activity_adjoint import _chosen_log_probability, _saved_states, leave_one_out
from general_jepa.stateful_jepa import HiddenState
from general_jepa.train_fourroom_full_activity import (
    DEFAULT_OUTPUT, EARLY, REPEATS, collect_saved, copy_parameters, episode_path,
    json_event, make_model, read_episode, round_directory,
)
from general_jepa.train_standard_ant_activity import load_training_host, write_json


AUDIT_OUTPUT = DEFAULT_OUTPUT.with_name("fourroom_first_update_audit_20261210")
AUDIT_SOURCES = (7, 11)
CLOSED_LOOP_SOURCES = (25, 30)


def load_parameters(model, path):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    copy_parameters(model, packet["parameters"])


@torch.no_grad()
def frozen_batch(model, episodes, *, check_behavior):
    """Replay the archived inputs once without optimizing the old behavior distribution."""
    reference = next(model.parameters())
    totals = defaultdict(float)
    query_rows = []
    for episode, advantage in zip(episodes, leave_one_out(episodes), strict=True):
        goal = episode["goal"].to(reference)[None]
        state = model.initial(episode["initial_anchor"].to(reference)[None])
        queries = {row["block_index"]: row for row in episode["decisions"]}
        for index, block in enumerate(episode["blocks"]):
            if index in queries:
                decision = queries[index]
                candidates = decision["candidates"].to(reference)
                path = model.rollout(state, candidates[None], goal)[0]
                scores = (path[:, -2:] - goal).square().sum((-1, -2))
                probabilities = mixed_probabilities(scores, decision["native_index"], decision["temperature"])
                if check_behavior:
                    torch.testing.assert_close(scores, decision["scores"].to(scores), rtol=2e-5, atol=2e-5)
                    torch.testing.assert_close(probabilities, decision["probabilities"].to(probabilities), rtol=2e-5, atol=2e-7)
                selected = decision["selected_index"]
                log_probability = float(probabilities[selected].log())
                totals["surrogate_sum"] += advantage * log_probability
                probe_paths = path.index_select(0, decision["probe_indices"].to(device=path.device))
                probe_mse = (probe_paths - decision["probe_observations"].to(reference)).square().mean(-1)
                totals["probe_block_mse_sum"] += float(probe_mse.sum())
                totals["probed_blocks"] += probe_mse.numel()
                query_rows.append(dict(source=episode["source"], repeat=episode["repeat"], raw=decision["raw_start"],
                                       selected_in_archive=selected, hard_choice=int(scores.argmin()),
                                       scores=scores.cpu().tolist(), centered_scores=(scores - scores.mean()).cpu().tolist(),
                                       probability_of_archived_choice=float(probabilities[selected]),
                                       true_probe_indices=decision["probe_indices"].tolist(),
                                       probe_mse=probe_mse.mean(-1).cpu().tolist()))
            observed = block["observed"]
            if observed is not None:
                pending = model.prior(state, block["action"].to(reference)[None], goal)
                actual = observed.to(reference)[None]
                totals["receipt_mse_sum"] += float((pending.prediction - actual).square().mean())
                totals["observations"] += 1
                state = model.receive(pending, actual)
    return dict(surrogate=totals["surrogate_sum"] / len(episodes),
                receipt_mse=totals["receipt_mse_sum"] / totals["observations"],
                probe_mse=totals["probe_block_mse_sum"] / totals["probed_blocks"],
                receipt_count=int(totals["observations"]), probe_block_count=int(totals["probed_blocks"]),
                episode_count=len(episodes), decision_count=len(query_rows), queries=query_rows)


def compare_queries(baseline, revised):
    center_squared, changed, selected_proba = 0., 0, 0.
    for old, new in zip(baseline, revised, strict=True):
        location = ["source", "repeat", "raw", "selected_in_archive"]
        if any(old[key] != new[key] for key in location):
            raise ValueError("The archived query inputs were not matched")
        delta = torch.tensor(new["centered_scores"]) - torch.tensor(old["centered_scores"])
        center_squared += float(delta.square().mean())
        changed += old["hard_choice"] != new["hard_choice"]
        selected_proba += new["probability_of_archived_choice"] - old["probability_of_archived_choice"]
    return dict(rms_centered_score_change=(center_squared / len(baseline)) ** 0.5,
                changed_hard_choices=changed, decisions=len(baseline),
                mean_archived_choice_probability_change=selected_proba / len(baseline))


@torch.enable_grad()
def late_credit_trace(model, episode, coefficient):
    """Trace just the final real choice back through this activity's first receipt."""
    reference = next(model.parameters())
    hidden, anchors = _saved_states(model, episode, reference, "early", verify_behavior=True)
    goal = episode["goal"].to(reference)[None]
    decision = episode["decisions"][-1]
    decision_block = decision["block_index"]

    def root(index):
        return HiddenState(hidden[index].to(reference).detach().requires_grad_(), anchors[index].to(reference)[None])

    state = root(decision_block)
    loss = coefficient * _chosen_log_probability(model, state, goal, decision, check_behavior=True)
    adjoint, = torch.autograd.grad(loss, state.hidden)
    norms = [float(adjoint.norm())]
    for index in reversed(range(decision_block)):
        block = episode["blocks"][index]
        state = root(index)
        pending = model.prior(state, block["action"].to(reference)[None], goal)
        committed = model.receive(pending, block["observed"].to(reference)[None])
        adjoint, = torch.autograd.grad(committed.hidden, state.hidden, grad_outputs=adjoint)
        if not bool(adjoint.isfinite().all()):
            raise FloatingPointError("Nonfinite final-choice credit on the real prefix")
        norms.append(float(adjoint.norm()))
    initial = model.initial(anchors[0].to(reference)[None])
    roles, = torch.autograd.grad(initial.hidden, (model.roles,), grad_outputs=adjoint)
    return dict(source=episode["source"], repeat=episode["repeat"], decision_raw=decision["raw_start"],
                real_receipts_to_initial=decision_block, signed_coefficient=coefficient,
                hidden_adjoint_l2_by_completed_blocks=list(reversed(norms)), initial_roles_gradient_l2=float(roles.norm()))


def frozen_replay(model, original, output):
    from general_jepa.fourroom_first_update_interventions import compare_interventions, first_update_interventions

    checkpoint = round_directory(original, EARLY, 1)
    episodes = [read_episode(episode_path(checkpoint, source, repeat), source, repeat, 1)
                for source in SPLIT["fit"] for repeat in range(REPEATS)]
    sampled_paths = {item["source"]: item for item in episodes
                     if item["source"] in AUDIT_SOURCES and item["repeat"] == 0}
    references = dict(initial=output / "INITIAL.pt", joint=checkpoint / "checkpoint.pt",
                      physical=output / "PHYSICAL_PAIRED.pt")
    models = {}
    interventions = {}
    for condition, path in references.items():
        began = time.perf_counter()
        load_parameters(model, path)
        metrics = frozen_batch(model, episodes, check_behavior=condition == "initial")
        if condition == "initial":
            route, advantage = next((item, advantage) for item, advantage in zip(episodes, leave_one_out(episodes), strict=True)
                                    if (item["source"], item["repeat"]) == (7, 1))
            write_json(output / "LATE_DECISION_CREDIT.json", late_credit_trace(model, route, advantage / len(episodes)))
        interventions[condition] = first_update_interventions(model, sampled_paths)
        metrics["seconds"] = time.perf_counter() - began
        models[condition] = metrics
        json_event(dict(event="frozen_replay_complete", condition=condition, seconds=metrics["seconds"]))
        write_json(output / f"FIXED_BATCH_{condition.upper()}.json", metrics)
    comparisons = {name: compare_queries(models[old]["queries"], models[new]["queries"])
                   for name, old, new in (("joint_vs_initial", "initial", "joint"),
                                           ("physical_vs_initial", "initial", "physical"),
                                           ("joint_vs_physical", "physical", "joint"))}
    write_json(output / "FIXED_BATCH.json", dict(
        models={name: {key: item for key, item in row.items() if key != "queries"} for name, row in models.items()},
        comparisons=comparisons, scope="Same recorded behavior batch; no performance estimate for the new policies."))
    write_json(output / "INTERVENTIONS.json", dict(records=interventions, comparisons=compare_interventions(
        interventions["initial"], interventions["joint"], interventions["physical"])))


def paired_closed_loop(model, original, output, device):
    if not (output / "FIXED_BATCH.json").is_file() or not (output / "INTERVENTIONS.json").is_file():
        raise ValueError("Frozen activity attribution must finish before actual closed-loop evaluation")
    frozen = load_training_host("fourroom", device).eval().requires_grad_(False)
    payload = torch.load(TASK_PACK, map_location="cpu", mmap=True, weights_only=False)
    (output / "setups").mkdir(exist_ok=True)
    paths = dict(joint=round_directory(original, EARLY, 1) / "checkpoint.pt", physical=output / "PHYSICAL_PAIRED.pt")
    rows = []
    for condition, path in paths.items():
        load_parameters(model, path)
        for source in CLOSED_LOOP_SOURCES:
            folder = output / "closed_loop" / condition
            episode = collect_saved(output, folder, model, frozen, payload, "early", source, 0, 4,
                                    selection="sample", collect_probes=False)
            rows.append(dict(condition=condition, source=source, success=episode["success"],
                             first_hit_raw=episode["first_hit_raw"], raw_steps=episode["raw_steps"],
                             seconds=episode["seconds"], decisions=len(episode["decisions"]),
                             trace=str(episode_path(folder, source, 0))))
            write_json(output / "PAIRED_CLOSED_LOOP.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("frozen", "closed-loop"))
    parser.add_argument("--original", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=AUDIT_OUTPUT)
    args = parser.parse_args()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.75, device)
    model = make_model(EARLY, device)
    with sdpa_kernel(SDPBackend.MATH):
        if args.stage == "frozen":
            frozen_replay(model, args.original, args.output)
        else:
            paired_closed_loop(model, args.original, args.output, device)


if __name__ == "__main__":
    main()
