"""Recount the completed FourRoom first-round receipts on CPU from recorded tensors."""

import argparse
import json
import math
from pathlib import Path

import torch


RESULTS = Path(__file__).resolve().parent / "results"
RUN = RESULTS / "fourroom_full_activity_20261210"
OUTPUT = RESULTS / "fourroom_first_update_audit_20261210" / "RECEIPT_AUDIT.json"
DECISION_TIMES = ("response_seconds", "planner_seconds", "candidate_seconds", "probe_seconds")
BLOCK_TIMES = ("issue_seconds", "submit_seconds")


def sum_times(records, names):
    totals = {}
    for name in names:
        values = [item[name] for item in records]
        assert all(math.isfinite(value) and value >= 0 for value in values), name
        totals[name] = math.fsum(values)
    return totals


def audit_episode(episode, source, repeat, goal_xy):
    decisions, blocks = episode["decisions"], episode["blocks"]
    seed = 110_000 + 16 * source + repeat
    assert (episode["source"], episode["repeat"], episode["sampling_seed"]) == (source, repeat, seed)
    assert (episode["selection"], episode["timing"]) == ("sample", "early")
    assert (episode["planner_seed"], episode["planner_warm_start"]) == (42 + source, False)
    assert episode["initial_anchor"].shape == episode["goal"].shape == (192,)
    assert tuple(decision["block_index"] for decision in decisions) == tuple(sorted({
        decision["block_index"] for decision in decisions
    }))
    assert decisions[0]["block_index"] == 0

    raw_end, receipts, partial, hit_ticks = 0, 0, 0, []
    factual_squared_errors = []
    for index, block in enumerate(blocks):
        raw_start, raw_end_next = block["raw_start"], block["raw_end"]
        consumed = raw_end_next - raw_start
        assert raw_start == raw_end and raw_start % 5 == 0 and 1 <= consumed <= 5
        assert block["success"].shape == block["distances"].shape == (consumed,)
        expected_distances = (block["xy"] - goal_xy).norm(dim=-1)
        torch.testing.assert_close(expected_distances, block["distances"].to(expected_distances),
                                   atol=2e-5, rtol=1e-6)
        assert torch.equal(block["success"], block["distances"] < 16.0)
        hit_ticks.extend(raw_start + tick + 1 for tick in block["success"].nonzero().flatten().tolist())
        assert block["issued_prediction"].shape == (192,)
        if consumed < 5:
            assert index == len(blocks) - 1 and bool(block["success"][-1])
            assert block["observed"] is None and block["hidden_after"] is None
            assert block["partial_observed"].shape == (192,) and block["partial_pixels"].shape == (224, 224, 3)
            partial += 1
        else:
            assert block["observed"].shape == (192,)
            assert block["partial_observed"] is None and block["hidden_after"].shape == (2, 192)
            factual_squared_errors.append(float((block["issued_prediction"] - block["observed"]).square().mean()))
            receipts += 1
        raw_end = raw_end_next
    first_hit = hit_ticks[0] if hit_ticks else -1
    assert hit_ticks in ([], [raw_end])
    assert episode["first_hit_raw"] == first_hit and episode["raw_steps"] == raw_end
    assert bool(hit_ticks) == episode["success"] and (hit_ticks or raw_end == 210)
    assert episode["cost"] == float(not hit_ticks)

    sampling_rng = torch.Generator(device="cpu").manual_seed(seed)
    last_planner_rng = None
    maximum_probability_error, target_blocks = 0., 0
    selected, probe_counts, log_probabilities, response_clocks = [], [], [], []
    for index, decision in enumerate(decisions):
        start = decision["block_index"]
        stop = decisions[index + 1]["block_index"] if index + 1 < len(decisions) else len(blocks)
        issued = blocks[start:stop]
        assert issued and issued[0]["raw_start"] == decision["raw_start"]
        assert issued[-1]["raw_end"] == decision["raw_end"]
        assert not hit_ticks or decision["raw_start"] < first_hit
        candidates, commands = decision["candidates"], decision["candidate_commands"]
        count, horizon, action_dim = candidates.shape
        raw = decision["raw_start"]
        # Author H23 schedule for 21 planned calls at nominal raw10 intervals.
        assert horizon == math.ceil(1 + 22 * (20 - raw // 10) / 20) and action_dim == 10
        commit_blocks = min(2, horizon, (210 - raw) // 5)
        assert len(issued) <= commit_blocks and (len(issued) == commit_blocks or decision["raw_end"] == first_hit)
        assert commands.shape == (count, 5 * horizon, 2)
        assert torch.isfinite(candidates).all() and torch.isfinite(commands).all()
        assert len(commands[:, :5 * commit_blocks].clamp(-1, 1).flatten(1).unique(dim=0)) == count

        native = decision["native_record"]
        bank, bank_costs = decision["native_bank_actions"], decision["native_bank_costs"]
        retained_ids = native["selected_sample_ids"]
        assert bank.shape == (1, 200, horizon, 10) and bank_costs.shape == (200,)
        torch.testing.assert_close(bank[0, retained_ids], candidates, rtol=0, atol=3e-6)
        assert torch.equal(bank_costs[retained_ids], decision["native_scores"])
        assert decision["native_index"] == 0 and int(bank_costs.argsort(stable=True)[0]) == retained_ids[0]
        assert native["raw"] == raw and native["horizon"] == horizon and native["effective_solver_seed"] == 42 + source
        assert native["native"]["num_samples"] == 200 and 30 <= native["native"]["n_iters"][0] <= 90
        assert native["selected_distinct_ranks"] == [
            rank for rank in (0, 1, 3, 7, 15, 31, 63, 127) if rank < native["distinct_pool_size"]
        ]
        if last_planner_rng is not None:
            assert torch.equal(decision["planner_sampler_before"], last_planner_rng)
        last_planner_rng = decision["planner_sampler_after"]

        temperature = min(horizon, 2) * episode["goal"].numel()
        assert decision["temperature"] == temperature and decision["scores"].shape == (count,)
        reconstructed = .7 * torch.softmax(-decision["scores"] / temperature, dim=0) + .1 / count
        reconstructed[0] += .2
        probabilities = decision["probabilities"]
        assert torch.equal(probabilities, decision["mixed_probabilities"])
        torch.testing.assert_close(probabilities, reconstructed, atol=1e-7, rtol=0)
        maximum_probability_error = max(maximum_probability_error, float((probabilities - reconstructed).abs().max()))
        assert torch.equal(sampling_rng.get_state(), decision["sampling_before"])
        # Replay the recorded actual distribution. Separately verify that
        # recomputing its scores on CPU produces the same categorical choice.
        reconstructed_rng = torch.Generator(device="cpu").set_state(decision["sampling_before"])
        picked = int(torch.multinomial(probabilities, 1, generator=sampling_rng))
        assert picked == int(torch.multinomial(reconstructed, 1, generator=reconstructed_rng))
        assert picked == decision["selected_index"] and torch.equal(sampling_rng.get_state(), decision["sampling_after"])
        assert float(probabilities[picked]) == decision["selected_probability"]
        log_probabilities.append(float(probabilities[picked].log()))
        selected.append(picked)
        response_clocks.append([decision["raw_start"], decision["raw_end"], horizon])

        for i, block in enumerate(issued):
            command = commands[picked, 5 * i:5 * (i + 1)]
            consumed = block["raw_end"] - block["raw_start"]
            assert torch.equal(block["action"], candidates[picked, i])
            assert torch.equal(block["issued_controls"], command)
            assert torch.equal(block["commanded_controls"], command[:consumed])
            assert torch.equal(block["actual_controls"], command[:consumed].clamp(-1, 1))

        probes = decision["probe_indices"].tolist()
        assert probes == sorted({0, picked})
        probe_latents = decision["probe_observations"]
        assert probe_latents.shape == (len(probes), horizon, 192)
        assert torch.isfinite(probe_latents).all()
        actual_distances = torch.cat([block["distances"] for block in issued])
        assert torch.equal(decision["probe_distances"][probes.index(picked), :len(actual_distances)],
                           actual_distances)
        probe_counts.append(len(probes))
        target_blocks += len(probes) * horizon

    seconds = {**sum_times(decisions, DECISION_TIMES), **sum_times(blocks, BLOCK_TIMES)}
    seconds["episode_seconds"] = episode["seconds"]
    seconds["native_solver_wall_seconds"] = math.fsum(item["native_record"]["native"]["wall_clock"] for item in decisions)
    seconds["native_solver_cuda_event_seconds"] = math.fsum(item["native_record"]["gpu_milliseconds"] for item in decisions) / 1000
    seconds["response_other_seconds"] = seconds["response_seconds"] - seconds["planner_seconds"] - seconds["candidate_seconds"]
    seconds["unallocated_episode_seconds"] = episode["seconds"] - math.fsum(
        seconds[name] for name in ("response_seconds", "probe_seconds", *BLOCK_TIMES)
    )
    assert seconds["unallocated_episode_seconds"] >= 0 and seconds["response_other_seconds"] >= 0
    return dict(source=source, repeat=repeat, seed=seed, cost=episode["cost"], first_hit_raw=first_hit,
                raw_steps=raw_end, decisions=len(decisions), raw_decision_spans_and_horizons=response_clocks,
                completed_receipts=receipts, terminal_partial_blocks=partial, probe_counts=probe_counts,
                physical_candidate_target_blocks=target_blocks, factual_mse=math.fsum(factual_squared_errors) / receipts,
                sampled_candidate_indices=selected, sampled_log_probability_sum=math.fsum(log_probabilities),
                maximum_probability_error=maximum_probability_error, seconds=seconds)


def audit(run):
    read = lambda name: json.loads(name.read_text(encoding="utf-8"))
    protocol = read(run / "PROTOCOL.json")
    assert (protocol["configured_horizon"], protocol["max_commit_raw"], protocol["deadline_raw"]) == (23, 10, 210)
    folder = run / "incremental_task_early" / "round_1"
    update = read(folder / "UPDATE.json")
    assert update["committed_updates"] == 1 and update["activity_gradient_applied"]
    rows = []
    for source in protocol["fit"]:
        # Only the stored target coordinates are used. The serialized
        # simulator state stays opaque bytes.
        setup = torch.load(run / "setups" / f"source{source:02d}.pt", map_location="cpu", weights_only=True)
        group, fact = [], None
        for repeat in range(4):
            file = folder / "episodes" / f"source{source:02d}_repeat{repeat}.pt"
            packet = torch.load(file, map_location="cpu", weights_only=True)
            episode = packet["episode"]
            assert (packet["source"], packet["repeat"], packet["sampling_seed"]) == (source, repeat, episode["sampling_seed"])
            root_and_goal = (episode["initial_anchor"], episode["goal"])
            if fact is None:
                fact = root_and_goal
            assert all(torch.equal(a, b) for a, b in zip(fact, root_and_goal, strict=True))
            group.append(audit_episode(episode, source, repeat, setup["goal_xy"]))
        assert [row["cost"] == 0 for row in group] == update["fit_by_source"][str(source)]
        sum_cost = sum(row["cost"] for row in group)
        for row in group:
            row["leave_one_out_cost"] = (sum_cost - row["cost"]) / 3
            row["signed_advantage"] = row["cost"] - row["leave_one_out_cost"]
            rows.append(row)

    metrics = update["metrics"]
    assert len(rows) == metrics["episodes"] == 24
    assert sum(row["decisions"] for row in rows) == metrics["decisions"] == 522
    assert sum(row["completed_receipts"] for row in rows) == metrics["factual_receipts"]
    assert sum(row["physical_candidate_target_blocks"] for row in rows) == metrics["candidate_target_blocks"]
    assert [row["signed_advantage"] for row in rows] == metrics["signed_advantages"]
    surrogate = math.fsum(row["signed_advantage"] * row["sampled_log_probability_sum"] for row in rows) / len(rows)
    assert math.isclose(surrogate, metrics["activity_loss"], abs_tol=2e-7)
    factual_mse = math.fsum(row["factual_mse"] * row["completed_receipts"] for row in rows) / metrics["factual_receipts"]
    assert math.isclose(factual_mse, metrics["factual_mse"], abs_tol=2e-7)
    with_credit = [row for row in rows if row["signed_advantage"] != 0]
    return dict(status="passed", scope="Completed incremental_task_early round 1 receipts only",
                totals=dict(episodes=len(rows), successes=sum(row["cost"] == 0 for row in rows),
                            decisions=metrics["decisions"], complete_receipts=metrics["factual_receipts"],
                            terminal_partial_blocks=sum(row["terminal_partial_blocks"] for row in rows),
                            candidate_target_blocks=metrics["candidate_target_blocks"],
                            episodes_with_nonzero_advantage=len(with_credit),
                            decisions_with_nonzero_advantage=sum(row["decisions"] for row in with_credit),
                            surrogate_from_saved_probabilities=surrogate, logged_surrogate=metrics["activity_loss"],
                            factual_mse_from_saved_predictions=factual_mse,
                            max_cpu_recomputed_probability_error=max(row["maximum_probability_error"] for row in rows)),
                evidence_boundary=[
                    "No model forward, policy optimization, or environment step was run for this audit.",
                    "All sampled controls come from the saved chosen candidate and match the action and clipping records. "
                    "In the collector, observation encoding follows execution, submission follows encoding, and physical "
                    "probes run on copies after actual choice; a post-run archive is not an independent test of data leakage.",
                    "Recorded solver wall time and CUDA event time are overlapping diagnostics inside planner wall time.",
                    "The unallocated episode remainder includes physical execution, rendering, encoding and bookkeeping. "
                    "Individual durations for these operations were not logged; setup and artifact writing are outside episode wall time.",
                ],
                source00_repeat0_timing_seconds=rows[0]["seconds"], episodes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = audit(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["totals"], indent=2))


if __name__ == "__main__":
    main()
