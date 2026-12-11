"""Check repeated shared native ticks at one already observed FourRoom boundary."""
from __future__ import annotations

import json
from pathlib import Path
import torch

from general_jepa.evaluate_dual_clock_fourroom import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "general_jepa/results/dual_clock_20261210"
EPISODE = ROOT / ("general_jepa/results/fourroom_full_activity_20261210/"
                  "incremental_task_early/round_1/episodes/source07_repeat0.pt")


def main():
    torch.set_num_threads(2)
    model, mechanism = load_checkpoint(RESULT / "fourroom_dual_task_checkpoint.pt", "cpu")
    episode = torch.load(EPISODE, map_location="cpu", weights_only=True)["episode"]
    goal, anchor = episode["goal"][None], episode["initial_anchor"][None]
    decision, = [d for d in episode["decisions"] if d["raw_start"] == 110]
    assert int(decision["block_index"]) == 22
    with torch.no_grad():
        state = model.initial(anchor, goal)
        for block in episode["blocks"][:22]:
            pending = model.prior(state, block["action"][None], goal)
            observed = block["observed"][None]
            state = model.receive(pending, observed)
        assert torch.equal(state.anchor, observed)
        # The same last factual boundary is read again. Reuse its issued
        # prediction, action condition and real observation as single facts.
        args = (pending.anchor, pending.goal, pending.condition, pending.prediction, observed)
        first = model.tick(state.hidden, *args)
        second = model.tick(first, *args)
        repeated_first = model.tick(state.hidden, *args)
        torch.testing.assert_close(first, repeated_first, rtol=0, atol=0)
        candidates = decision["candidates"][:, 0]
        goals = goal.expand(len(candidates), -1)
        condition = model.host.action_embedding(candidates[:, None].contiguous())
        probe_indices = decision["probe_indices"]
        truth = decision["probe_observations"][:, 0]
        states = (state.hidden, first, second)
        predictions = [
            model._physical(h.expand(len(candidates), -1, -1),
                            state.anchor.expand(len(candidates), -1), condition)
            for h in states
        ]
        scores = [(prediction - goals).square().sum(-1) for prediction in predictions]
        means = [score - score.mean() for score in scores]
        if not all(bool(v.isfinite().all()) for v in (*states, *predictions, *scores)):
            raise FloatingPointError("Nonfinite state, physical prediction or score")
        data = dict(
            checkpoint="fourroom_dual_task_checkpoint.pt", source=7, repeat=0,
            raw_boundary=110, factual_prefix_blocks=22, expected_public_ticks=45,
            actual_public_ticks=state.ticks, mechanism=mechanism,
            boundary="same signed prior, prior anchor, action condition, goal and actual outcome",
            true_anchor_equal=torch.equal(state.anchor, observed),
            repeated_first_exact=torch.equal(first, repeated_first),
            hidden_norm=[float(h.norm()) for h in states],
            hidden_delta_norm=[float((first-state.hidden).norm()), float((second-first).norm())],
            prediction_delta_rms=[float((predictions[1]-predictions[0]).square().mean().sqrt()),
                                  float((predictions[2]-predictions[1]).square().mean().sqrt())],
            candidate_centered_score_delta_rms=[float((means[1]-means[0]).square().mean().sqrt()),
                                                float((means[2]-means[1]).square().mean().sqrt())],
            candidate_first_block_scores=[score.tolist() for score in scores],
            candidate_first_block_picks=[int(score.argmin()) for score in scores],
            probed_candidate_indices=probe_indices.tolist(),
            probe_first_block_mse=[float((p[probe_indices]-truth).square().mean()) for p in predictions],
            finite=True,
            scope="Three readouts of first-block candidates at one fixed real boundary; "
                  "counterfactual ticks do not submit new facts or execute actions",
        )
    (RESULT / "FOURROOM_FIXED_BOUNDARY_TICKS.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
