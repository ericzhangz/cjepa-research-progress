"""Check dual-clock behavior and gradient replay on saved real FourRoom activities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from general_jepa.fourroom_full_activity import candidate_scores
from general_jepa.stateful_jepa import DualClockJEPA, DualClockState, HiddenContinuationJEPA
from general_jepa.train_standard_ant_activity import load_training_host


ROOT = Path(__file__).resolve().parent
FIT = ROOT / "results/fourroom_full_activity_20261210/incremental_task_early/round_1/episodes/source07_repeat0.pt"
DEV = ROOT / "results/fourroom_first_update_audit_20261210/closed_loop/physical/episodes/source30_repeat0.pt"
OUTPUT = ROOT / "results/dual_clock_activity_20261211/FOURROOM_REPLAY.json"


def packet(path):
    return torch.load(path, map_location="cpu", weights_only=True)["episode"]


def make_model(device, mechanism):
    torch.manual_seed(1024)
    host = load_training_host("fourroom", device)
    if mechanism in {"dual", "event"}:
        return DualClockJEPA(host, visual_dim=192, mechanism=mechanism).eval()
    return HiddenContinuationJEPA(host, visual_dim=192, mechanism=mechanism).eval()


def elapsed(device, fn):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    value = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return value, time.perf_counter() - start


def comparison(model, episode, device):
    goal = episode["goal"].to(device)[None]
    anchor = episode["initial_anchor"].to(device)[None]
    state = model.initial(anchor, goal)
    block = episode["blocks"][0]
    action = block["action"].to(device)[None]
    observed = block["observed"].to(device)[None]
    pending, issue_seconds = elapsed(device, lambda: model.prior(state, action, goal))
    result, receive_seconds = elapsed(device, lambda: model.receive(pending, observed))
    assert torch.equal(result.anchor, observed)
    assert result.ticks == 3 and torch.isfinite(result.hidden).all()
    decision = episode["decisions"][1]
    candidates = decision["candidates"].to(device)
    saved = result.hidden.clone()
    scores, menu_seconds = elapsed(device, lambda: candidate_scores(model, result, candidates, goal))
    reverse = candidate_scores(model, result, candidates.flip(0), goal).flip(0)
    torch.testing.assert_close(scores, reverse, rtol=2e-5, atol=2e-5)
    assert torch.equal(saved, result.hidden)
    imagined = model.receive(pending, pending.prediction)
    private, private_prediction = model._private_block(state.hidden, state.anchor, action, goal)
    torch.testing.assert_close(imagined.hidden, private)
    torch.testing.assert_close(imagined.anchor, private_prediction)
    # Reset at an identical factual root and hold the menu fixed. This measures
    # candidate consumption of previously processed interaction, without using
    # the terminal label or claiming a useful action change.
    reset = DualClockState(model.roles[:model.memory_tokens][None], observed, result.ticks)
    reset_scores = candidate_scores(model, reset, candidates, goal)
    delta = scores - reset_scores
    centered = delta - delta.mean()
    paths = model.rollout(result, candidates[None], goal)[0]
    native_anchor = result.anchor.expand(len(candidates), -1)
    native_path = []
    for candidate_action in candidates.unbind(1):
        native_anchor = model.host.predict(native_anchor[:, None], candidate_action[:, None])
        native_path.append(native_anchor)
    native_path = torch.stack(native_path, dim=1)
    difference = paths - native_path
    assert torch.isfinite(scores).all() and torch.isfinite(centered).all()
    return dict(issue_seconds=issue_seconds, receive_seconds=receive_seconds,
                menu_seconds=menu_seconds, horizon=int(candidates.shape[1]),
                candidates=int(len(candidates)), public_ticks=result.ticks,
                first_issued_mse=float((pending.prediction-observed).square().mean()),
                query_order_isolated=True, private_factual_equal_on_same_outcome=True,
                hidden_reset_centered_score_rms=float(centered.square().mean().sqrt()),
                actual_menu_choice=int(scores.argmin()), reset_menu_choice=int(reset_scores.argmin()),
                released_input="same full 192D visual anchor and normalized packed action; native history=1",
                released_single_step_rms=float(difference[:, 0].square().mean().sqrt()),
                released_sequence_rms=float(difference.square().mean().sqrt()),
                released_sequence_horizon=int(candidates.shape[1]))


def replay(model, episode, device):
    goal = episode["goal"].to(device)[None]
    anchor = episode["initial_anchor"].to(device)[None]
    state = model.initial(anchor, goal)
    prediction_errors, norms = [], []
    start = time.perf_counter()
    for block in episode["blocks"]:
        if block["observed"] is None:
            break
        action = block["action"].to(device)[None]
        observed = block["observed"].to(device)[None]
        pending = model.prior(state, action, goal)
        prediction_errors.append(float((pending.prediction - observed).square().mean()))
        state = model.receive(pending, observed)
        assert torch.equal(state.anchor, observed)
        assert bool(torch.isfinite(state.hidden).all())
        norms.append(float(state.hidden.norm()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return dict(complete_blocks=len(norms), final_ticks=state.ticks, seconds=time.perf_counter()-start,
                issue_mse=sum(prediction_errors)/len(prediction_errors),
                max_hidden_l2=max(norms), final_hidden_l2=norms[-1])


def equal_late_replay(model, episode, device):
    """Recreate the same history at request time with all original boundary ticks."""
    goal = episode["goal"].to(device)[None]
    anchor = episode["initial_anchor"].to(device)[None]

    def advance(state, block):
        action = block["action"].to(device)[None]
        observed = block["observed"].to(device)[None]
        return model.receive(model.prior(state, action, goal), observed)

    public = model.initial(anchor, goal)
    decisions = {d["block_index"]: d for d in episode["decisions"]}
    scheduled = (2, 22)
    checks = []
    for index, block in enumerate(episode["blocks"], 1):
        if block["observed"] is None:
            break
        public = advance(public, block)
        if index not in scheduled:
            continue
        late = model.initial(anchor, goal)
        for old_block in episode["blocks"][:index]:
            late = advance(late, old_block)
        candidates = decisions[index]["candidates"].to(device)
        public_score = candidate_scores(model, public, candidates, goal)
        late_score = candidate_scores(model, late, candidates, goal)
        torch.testing.assert_close(public.hidden, late.hidden, rtol=0, atol=0)
        torch.testing.assert_close(public_score, late_score, rtol=0, atol=0)
        checks.append(dict(blocks=index, ticks=public.ticks,
                           max_hidden_difference=float((public.hidden-late.hidden).abs().max()),
                           max_score_difference=float((public_score-late_score).abs().max())))
    late = model.initial(anchor, goal)
    for old_block in episode["blocks"][:index]:
        if old_block["observed"] is None:
            break
        late = advance(late, old_block)
    torch.testing.assert_close(public.hidden, late.hidden, rtol=0, atol=0)
    return dict(checks=checks, final_ticks=public.ticks,
                terminal_max_hidden_difference=float((public.hidden-late.hidden).abs().max()),
                scope="Identical deterministic boundary/tick replay; no wall deadline measured")


def gradient_check(model, episode, device):
    goal = episode["goal"].to(device)[None]
    anchor = episode["initial_anchor"].to(device)[None]
    blocks = episode["blocks"][:2]
    candidates = episode["decisions"][1]["candidates"].to(device)
    params = [p for p in model.parameters() if p.requires_grad]

    def objective(recompute):
        state = model.initial(anchor, goal)
        grounding = 0.
        for block in blocks:
            action = block["action"].to(device)[None]
            observed = block["observed"].to(device)[None]

            def step(hidden, current_anchor, action, goal, observed):
                before = DualClockState(hidden, current_anchor, 0)
                pending = model.prior(before, action, goal)
                after = model.receive(pending, observed)
                return after.hidden, pending.prediction

            if recompute:
                hidden, prediction = checkpoint(step, state.hidden, state.anchor, action, goal, observed,
                                                use_reentrant=False)
            else:
                hidden, prediction = step(state.hidden, state.anchor, action, goal, observed)
            grounding = grounding + (prediction - observed).square().mean()
            state = DualClockState(hidden, observed, 0)
        # The fixed actual candidate menu yields differentiable probabilities.
        scores = candidate_scores(model, state, candidates, goal, checkpoint_forecast=recompute)
        loss = torch.softmax(-scores / (2 * goal.shape[-1]), dim=0)[0] + .1 * grounding
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        return loss.detach(), [None if g is None else g.detach() for g in grads]

    full, full_seconds = elapsed(device, lambda: objective(False))
    checked, checked_seconds = elapsed(device, lambda: objective(True))
    torch.testing.assert_close(full[0], checked[0], rtol=2e-5, atol=2e-6)
    errors = []
    for first, second in zip(full[1], checked[1], strict=True):
        assert (first is None) == (second is None)
        if first is not None:
            assert bool(first.isfinite().all()) and bool(second.isfinite().all())
            torch.testing.assert_close(first, second, rtol=3e-4, atol=2e-7)
            errors.append(float((first-second).abs().max()))
    return dict(loss=float(full[0]), full_seconds=full_seconds, checkpoint_seconds=checked_seconds,
                max_absolute_parameter_gradient_difference=max(errors), checked_parameters=len(errors),
                factual_blocks=2, candidate_horizon=int(candidates.shape[1]))


def legacy_first_transition(mechanism, episode, device):
    model = make_model(device, mechanism)
    goal = episode["goal"].to(device)[None]
    anchor = episode["initial_anchor"].to(device)[None]
    action = episode["blocks"][0]["action"].to(device)[None]
    observed = episode["blocks"][0]["observed"].to(device)[None]
    root = model.initial(anchor)
    pending, issue_seconds = elapsed(device, lambda: model.prior(root, action, goal))
    state, receipt_seconds = elapsed(device, lambda: model.receive(pending, observed))
    assert torch.equal(state.anchor, observed) and bool(state.hidden.isfinite().all())
    return dict(issue_seconds=issue_seconds, receive_seconds=receipt_seconds,
                issue_mse=float((pending.prediction-observed).square().mean()),
                hidden_l2=float(state.hidden.norm()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--legacy-only", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    episodes = {"fit7": packet(FIT), "dev30": packet(DEV)}
    output = {"scope": "Locked factual archives, no training or environment collection", "arms": {}}
    if args.legacy_only:
        with sdpa_kernel(SDPBackend.MATH), torch.no_grad():
            for mechanism in ("incremental", "recurrent"):
                output["arms"][mechanism] = legacy_first_transition(mechanism, episodes["fit7"], device)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(json.dumps(output, ensure_ascii=False), flush=True)
        return
    with sdpa_kernel(SDPBackend.MATH):
        for mechanism in ("dual", "event"):
            model = make_model(device, mechanism)
            with torch.no_grad():
                rows = {name: dict(replay=replay(model, episode, device),
                                   first_transition=comparison(model, episode, device),
                                   late_replay=equal_late_replay(model, episode, device))
                        for name, episode in episodes.items()}
            output["arms"][mechanism] = rows
            if mechanism == "dual":
                output["gradient_check"] = gradient_check(model, episodes["fit7"], device)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
