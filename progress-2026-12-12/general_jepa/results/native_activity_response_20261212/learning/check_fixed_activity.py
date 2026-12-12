"""Post-fit fixed record check. No updates, rollout generation or outcome imputation."""
from math import fsum
import json

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.evaluate_dual_clock_fourroom import load_checkpoint
from general_jepa.train_native_activity import STUDY, batch_data, measure, setup
from general_jepa.train_standard_ant_activity import write_json


def rows(stats):
    return {(e["round"], e["source"], e["repeat"]): e
            for b in stats["batches"] for e in b["trajectories"]}


@torch.no_grad()
def main():
    device = setup()
    logged = batch_data()
    out = {}
    with sdpa_kernel(SDPBackend.MATH):
        for arm in ("shared", "shared_phys"):
            model, clock = load_checkpoint(STUDY/arm/"step4.pt", device)
            assert clock == "dual" and model.mix_scope == "shared"
            saved = json.loads((STUDY/arm/"fit.json").read_text(encoding="utf-8"))["final"]
            reference = measure(model, logged)
            x, z = rows(reference), rows(saved)
            assert x.keys() == z.keys() and len(x) == 48
            error = max(abs(x[k]["weight"]-z[k]["weight"]) for k in x)
            assert error < 1e-5
            model.mix_scope = "initial_query"
            ablated = measure(model, logged)
            y = rows(ablated)
            assert x.keys() == y.keys()
            records = []
            for k, row in x.items():
                assert row["advantage"] == y[k]["advantage"]
                records.append(dict(round=k[0], source=k[1], repeat=k[2], advantage=row["advantage"],
                                    on=row["weight"], off=y[k]["weight"],
                                    contribution=(row["weight"]-y[k]["weight"])*row["advantage"]/len(x)))
            effect = fsum(r["contribution"] for r in records)
            assert abs(reference["activity"]-ablated["activity"]-effect) < 1e-12
            metrics = ("activity", "actual", "probes")
            summary = dict(on={k:reference[k] for k in metrics}, off={k:ablated[k] for k in metrics},
                           activity_delta=effect, max_weight_error=error,
                           per_round=[fsum(r["contribution"] for r in records if r["round"] == i)*2 for i in (1,2)])
            print(arm, summary, flush=True)
            out[arm] = dict(summary=summary, rows=records)
    write_json(STUDY/"FIT_INTERVENTION.json", out)


if __name__ == "__main__":
    main()
