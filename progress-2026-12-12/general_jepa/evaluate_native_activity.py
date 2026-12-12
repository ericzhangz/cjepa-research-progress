"""Paired real FourRoom evaluation of the frozen native-work study."""
from __future__ import annotations

from math import fsum

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.audit_recorded_activity import check_commitments
from general_jepa.evaluate_dual_clock_fourroom import SETUPS, load_checkpoint
from general_jepa.fourroom_activity_tree_data import TASK_PACK, save_pt
from general_jepa.fourroom_full_activity import _score_paths, collect_episode, mixed_probabilities
from general_jepa.full_activity_adjoint import _check_episode
from general_jepa.train_fourroom_full_activity import serial_tensors, shared_setup
from general_jepa.train_native_activity import STUDY, ARMS, setup
from general_jepa.train_standard_ant_activity import load_training_host, write_json

DEV = (25, 29, 30, 34)
MODES = ("sample", "hard")
NO_POST = "initial_query"


def sample_choice(selection, d, scores, probs):
    if selection == "hard":
        return int(scores.argmin())
    generator = torch.Generator(device="cpu").set_state(d["sampling_before"])
    return int(torch.multinomial(probs, 1, generator=generator))


def verify(ep):
    _check_episode(ep)
    check_commitments(ep)
    assert ep["planner_seed"] == 42+ep["source"] and not ep["planner_warm_start"]
    assert ep["raw_steps"] == (ep["first_hit_raw"] if ep["success"] else 210)
    gen = torch.Generator(device="cpu").manual_seed(ep["sampling_seed"])
    last = None
    for d in ep["decisions"]:
        assert torch.equal(gen.get_state(), d["sampling_before"])
        if ep["selection"] == "sample":
            assert d["selected_index"] == int(torch.multinomial(d["mixed_probabilities"], 1, generator=gen))
        assert torch.equal(gen.get_state(), d["sampling_after"])
        record = d["native_record"]
        assert record["native"]["num_samples"] == 200 and 0 < record["native"]["n_iters"][0] <= 90
        assert record["raw"] == d["raw_start"] and record["horizon"] == d["candidates"].size(1)
        assert record["selected_distinct_ranks"] == [0, 1, 3, 7, 15, 31, 63, 127][:len(d["candidates"])]
        if last is not None:
            assert torch.equal(d["planner_sampler_before"], last)
        last = d["planner_sampler_after"]
        assert d["probe_indices"].tolist() == sorted({0, d["selected_index"]})
        assert d["scores"].isfinite().all() and d["probe_observations"].isfinite().all()


def statistics(ep):
    ds, bs = ep["decisions"], ep["blocks"]
    complete = [b for b in bs if b["observed"] is not None]
    probe = torch.cat([d["probe_mse_by_block"].flatten() for d in ds])
    issue_gap = torch.stack([d["chosen_first_prediction"] - bs[d["block_index"]]["issued_prediction"] for d in ds])
    return dict(source=ep["source"], selection=ep["selection"], success=ep["success"],
                first_hit_raw=ep["first_hit_raw"], raw=ep["raw_steps"], decisions=len(ds),
                blocks=len(bs), complete=len(complete), probes=probe.numel(),
                actual_sse=fsum(float((b["issued_prediction"]-b["observed"]).square().mean()) for b in complete),
                probe_sse=float(probe.double().sum()), first_gap_sse=float(issue_gap.double().square().mean(-1).sum()),
                solves=sum(not d["planner_reused"] for d in ds), seconds=ep["seconds"],
                private_seconds=fsum(d["candidate_seconds"] for d in ds),
                issue_seconds=fsum(b["issue_seconds"] for b in bs),
                submit_seconds=fsum(b["submit_seconds"] for b in bs),
                probes_seconds=fsum(d["probe_seconds"] for d in ds),
                response_seconds=fsum(d["response_seconds"] for d in ds),
                planner_seconds=fsum(d["planner_seconds"] for d in ds),
                original_solve_seconds=fsum(d["original_solve_seconds"] for d in ds))


@torch.no_grad()
def replay(model, ep, *, reference=False):
    """Evaluate a complete policy on the shared arm's facts, menus and probe targets."""
    device = model.roles.device
    goal = ep["goal"][None].to(device)
    state = model.initial(ep["initial_anchor"][None].to(device), goal)
    decisions = {d["block_index"]: d for d in ep["decisions"]}
    rows, errors = [], []
    for t, block in enumerate(ep["blocks"]):
        if t in decisions:
            d = decisions[t]
            forecast = model.rollout(state, d["candidates"][None].to(device), goal)[0]
            score = _score_paths(forecast, goal)
            prob = mixed_probabilities(score, 0, d["temperature"]).cpu()
            score, forecast = score.cpu(), forecast.cpu()
            if not (torch.isfinite(score).all() and torch.isfinite(forecast).all()):
                raise FloatingPointError("Nonfinite private prediction")
            chosen = sample_choice(ep["selection"], d, score, prob)
            pred = forecast[d["probe_indices"]]
            if reference:
                for a, b in ((score, d["scores"]), (prob, d["mixed_probabilities"]),
                             (pred, d["probe_predictions"])):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                assert chosen == d["selected_index"]
            observed = d["probe_observations"]
            truth = _score_paths(observed, ep["goal"][None])
            if reference:
                torch.testing.assert_close(truth, d["probe_true_scores"], rtol=0, atol=0)
            pair = {}
            if len(pred) == 2:
                diff = pred[1]-pred[0] - (observed[1]-observed[0])
                margin = float(truth[1]-truth[0])
                estimated = float(score[d["probe_indices"][1]] - score[0])
                pair = dict(contrast_sse=float(diff.square().mean(-1).double().sum()),
                            contrast_blocks=len(diff), true_margin=margin, estimated_margin=estimated)
            delta = score.double() - d["scores"].double()
            rows.append(dict(raw=d["raw_start"], chosen=chosen, observed_choice=d["selected_index"],
                             top=int(score.argmin()), observed_top=int(d["scores"].argmin()),
                             centered_rms=float((delta-delta.mean()).square().mean().sqrt()),
                             probability_tv=float((prob.double()-d["mixed_probabilities"].double()).abs().sum()/2),
                             probes=pred.size(0)*pred.size(1),
                             probe_sse=float((pred-observed).square().mean(-1).double().sum()), **pair))
        pending = model.prior(state, block["action"][None].to(device), goal)
        if reference:
            torch.testing.assert_close(pending.prediction[0].cpu(), block["issued_prediction"], rtol=0, atol=0)
        if block["observed"] is not None:
            truth = block["observed"][None].to(device)
            errors.append(float((pending.prediction-truth).square().mean()))
            state = model.receive(pending, truth)
            if reference:
                torch.testing.assert_close(state.hidden[0].cpu(), block["hidden_after"], rtol=0, atol=0)
    assert len(rows) == len(decisions)
    return dict(decisions=rows, actual_sse=fsum(errors), complete=len(errors),
                flips=[r["raw"] for r in rows if r["chosen"] != r["observed_choice"]])


def episode(arm, model, frozen, snapshot, mode, cache):
    src = snapshot["source"]
    seed = 150000 + 16*src
    path = STUDY/arm/mode/f"source{src:02d}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["arm"] == arm and saved["encoder_cudnn_tf32"] is True
        ep = saved["episode"]
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        ep = collect_episode(model, frozen, None, src, 0, seed, timing="early",
                             setup_snapshot=snapshot, selection=mode, collect_probes=True,
                             frozen_menu_cache=cache)
        ep = serial_tensors(ep)
        ep.pop("setup_snapshot")
        verify(ep)
        save_pt(path, dict(arm=arm, encoder_cudnn_tf32=torch.backends.cudnn.allow_tf32, episode=ep))
    assert (ep["source"], ep["selection"], ep["sampling_seed"]) == (src, mode, seed)
    verify(ep)
    return ep


def contrast(ep, base):
    a, b = (torch.cat([block["actual_controls"] for block in trace["blocks"]]) for trace in (ep, base))
    n = min(len(a), len(b))
    changed = (a[:n] != b[:n]).any(-1)
    if not changed.any():
        assert torch.equal(a, b) and ep["first_hit_raw"] == base["first_hit_raw"]
    return dict(first_different_action=int(changed.nonzero()[0,0]) if changed.any() else None,
                different_steps=int(changed.sum()), common_steps=n)


def main():
    device = setup()
    # Archived pixels were encoded with cuDNN TF32, while matmul used FP32.
    # The fit uses stored latents without running the pixel encoder.
    torch.backends.cudnn.allow_tf32 = True
    models = {}
    for arm in ARMS:
        assert (STUDY/arm/"fit.json").exists()
        models[arm], clock = load_checkpoint(STUDY/arm/"step4.pt", device)
        assert clock == "dual" and models[arm].mix_scope == arm.removesuffix("_phys")
    models[NO_POST], _ = load_checkpoint(STUDY/"shared"/"step4.pt", device)
    models[NO_POST].mix_scope = NO_POST
    frozen = load_training_host("fourroom", device).eval().requires_grad_(False)
    payload = torch.load(TASK_PACK, map_location="cpu", mmap=True, weights_only=False)
    (STUDY/"setups").mkdir(exist_ok=True)
    results, matched = [], []
    with sdpa_kernel(SDPBackend.MATH):
        for source in DEV:
            cache = {}
            if source in (25, 30):
                name = f"source{source:02d}.pt"
                snapshot = torch.load(SETUPS / name, map_location="cpu", weights_only=True)
                if not (STUDY/"setups"/name).exists():
                    save_pt(STUDY/"setups"/name, snapshot)
            else:
                snapshot = shared_setup(STUDY, frozen, payload, source)
            for mode in MODES:
                base = None
                for arm, model in models.items():
                    if arm == "shared":
                        base = episode(arm, model, frozen, snapshot, mode, cache)
                        if source in (25, 30):
                            from general_jepa.train_dual_clock_fourroom_offline import OUT
                            path = OUT/"fourroom_closed_loop"/"dual_task"/f"source{source:02d}.pt"
                            old = torch.load(path, map_location="cpu", weights_only=True)["episode"]
                            for field in ("initial_anchor", "goal"):
                                assert torch.equal(old[field], base[field])
                            for field in ("native_bank_actions", "native_bank_costs", "candidates",
                                          "native_scores", "planner_sampler_after"):
                                assert torch.equal(old["decisions"][0][field], base["decisions"][0][field])
                    same = replay(model, base, reference=arm == "shared")
                    matched.append(dict(arm=arm, source=source, selection=mode, **same))
                    write_json(STUDY/"MATCHED.json", matched)
                    if arm == NO_POST:
                        assert same["decisions"][0]["centered_rms"] == 0
                        if not same["flips"]:
                            print(source, mode, arm, "same commitments throughout", flush=True)
                            continue
                    ep = base if arm == "shared" else episode(arm, model, frozen, snapshot, mode, cache)
                    assert torch.equal(base["goal"], ep["goal"])
                    assert torch.equal(base["initial_anchor"], ep["initial_anchor"])
                    for d, row in zip(ep["decisions"], same["decisions"]):
                        assert d["raw_start"] == row["raw"] and d["selected_index"] == row["chosen"]
                        if row["chosen"] != row["observed_choice"]:
                            break
                    result = dict(arm=arm, **statistics(ep), **contrast(ep, base))
                    results.append(result)
                    write_json(STUDY/"EVALUATION.json", results)
                    print(source, mode, arm, "first hit", ep["first_hit_raw"], "decision flips", same["flips"],
                          "new solves", result["solves"], "sec", round(ep["seconds"], 1), flush=True)
    assert len(matched) == len(DEV)*len(MODES)*len(models)
    assert sum(row["arm"] in ARMS for row in results) == len(DEV)*len(MODES)*len(ARMS)


if __name__ == "__main__":
    main()
