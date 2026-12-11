"""Cross-check learned query parameters against learned factual-history states."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from general_jepa.evaluate_dual_clock_fourroom import load_checkpoint
from general_jepa.fourroom_full_activity import candidate_scores, mixed_probabilities
from general_jepa.train_dual_clock_fourroom_offline import archive

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "general_jepa/results/dual_clock_20261210"


def main():
    torch.set_num_threads(2)
    a, _ = load_checkpoint(RESULT / "fourroom_dual_task_checkpoint.pt", "cpu")
    b, _ = load_checkpoint(RESULT / "fourroom_dual_physical_checkpoint.pt", "cpu")
    rows = []
    with torch.no_grad():
        for episode, decision, baseline in archive():
            goal = episode["goal"][None]
            histories = {}
            for name, model in (("A", a), ("B", b)):
                state = model.initial(episode["initial_anchor"][None], goal)
                for block in episode["blocks"][:int(decision["block_index"])]:
                    state = model.receive(model.prior(state, block["action"][None], goal),
                                          block["observed"][None])
                histories[name] = state
            assert torch.equal(histories["A"].anchor, histories["B"].anchor)
            selected = int(decision["selected_index"])
            behavior = float(decision["probabilities"][selected])
            advantage = float(episode["cost"]) - baseline
            combinations = {}
            for query_name, model in (("A", a), ("B", b)):
                for history_name in ("A", "B"):
                    scores = candidate_scores(model, histories[history_name], decision["candidates"], goal)
                    pi = mixed_probabilities(scores, int(decision["native_index"]),
                                             float(decision["temperature"]))
                    combinations[query_name + history_name] = dict(
                        score=scores.tolist(), centered=(scores-scores.mean()).tolist(),
                        selected_probability=float(pi[selected]), winner=int(scores.argmin()),
                        estimate=advantage*float(pi[selected])/behavior)
            rows.append(dict(source=episode["source"], repeat=episode["repeat"], raw=110,
                             advantage=advantage, behavior=behavior,
                             states_l2=float((histories["A"].hidden-histories["B"].hidden).norm()),
                             combinations=combinations))
    mean = {key: sum(row["combinations"][key]["estimate"] for row in rows)/len(rows)
            for key in ("AA", "AB", "BA", "BB")}
    h_effect=.5*((mean["AA"]-mean["AB"])+(mean["BA"]-mean["BB"]))
    q_effect=.5*((mean["AA"]-mean["BA"])+(mean["AB"]-mean["BB"]))
    delta=mean["AA"]-mean["BB"]
    assert abs(h_effect+q_effect-delta) < 1e-12
    report = dict(scope="raw110; eight real behavior roots; fixed current menu; "
                        "single intervention then archived behavior continuation",
                  AA=mean["AA"], AB=mean["AB"], BA=mean["BA"], BB=mean["BB"],
                  history_effect=h_effect, query_effect=q_effect, total_delta=delta,
                  additivity_error=abs(h_effect+q_effect-delta), rows=rows)
    (RESULT / "FOURROOM_OFFLINE_CHECKPOINT_CROSS.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))


if __name__ == "__main__":
    main()
