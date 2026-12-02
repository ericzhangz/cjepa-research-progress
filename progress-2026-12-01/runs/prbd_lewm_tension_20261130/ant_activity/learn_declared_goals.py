"""Train and measure the existing receiver over the entire locked Ant goal bank."""
from collections import defaultdict
from pathlib import Path
import json
import time

import h5py
import numpy as np
import psutil
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from learn_factual import (AntHost, BUDGET, FactualPilot, ROOTS, ant_activity_outcome,
                           append, backward_pair, evaluate, load_episode)

HERE = Path(__file__).resolve().parent
GOALS = tuple(range(10, 42))
FIT = tuple(range(42, 48))
DEV = (48, 49)


def load_pairs(data, host):
    pairs = []
    for start in range(0, len(GOALS), 2):
        ids = GOALS[start:start + 2]
        groups = [data[f"goals/{g}"] for g in ids]
        with torch.no_grad():
            goals = host.prepare_visual(np.stack([g["pixels"][0] for g in groups]),
                                        np.stack([g["proprio"][0] for g in groups])).base
        pairs.append((ids, goals, [g["sampled_xy"][0] for g in groups]))
    return pairs


def episode_pairs(data, host, i, pairs):
    group = data[f"episodes/{i}"]
    ep = load_episode(group, host, pairs[0][2])
    if ep is None:
        return []
    xy = group["raw_xy"][:]
    panel = []
    for ids, goals, goal_xy in pairs:
        outcomes = [ant_activity_outcome(xy, g, budget_raw=BUDGET, query_raw=0) for g in goal_xy]
        if not all(y.complete_budget_record for y in outcomes):
            raise ValueError("Missing positions must not depend on goal")
        panel.append((ids, goals, dict(ep, y=goals.new_tensor([float(y.success) for y in outcomes]),
                                      first=[y.first_hit_raw_exact for y in outcomes])))
    return panel


def join_predictions(folder):
    count = 0
    for split in ("fit", "development"):
        path = folder/split/"development.jsonl"
        if not path.exists():
            continue
        joined = {}
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = r["episode"], r["goal_episode"], r["raw"]
            out = joined.setdefault(key, {k:r[k] for k in ("episode", "goal_episode", "raw", "success", "first_hit")})
            arm = "swapped" if r["arm"] == "swapped_goal" else r["arm"]
            if arm in out or arm+"_mse" in out:
                raise ValueError("Repeated action query/goal/arm")
            out[arm+"_mse"] = r["mse"]
            if r["probability"] is not None:
                out[arm] = r["probability"]
        for r in joined.values():
            if not all(k in r for k in ("full", "no_prep", "swapped", "exact_late", "F0_mse")):
                raise ValueError("Incomplete paired evidence")
            append(folder/"factual_rows.jsonl", r)
            count += 1
    return count


def main():
    spec = json.loads((HERE/"extension_protocol.json").read_text())
    verification = json.loads((HERE/"extension_verification.json").read_text())
    if verification["status"] != "verified_fixed_ant_extension":
        raise ValueError("Train source episode/goal checks incomplete")
    if (tuple(spec["goal_episode_ids"]), tuple(spec["fit_episode_ids"]),
            tuple(spec["development_episode_ids"])) != (GOALS, FIT, DEV):
        raise ValueError("Locked episode identities changed")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1., 4 * 1024**3 / torch.cuda.get_device_properties(0).total_memory))
    host = AntHost("cuda")
    host.enable_entry_adapter()
    model = FactualPilot(host).to("cuda").eval()
    trainable = {k:p for k,p in model.named_parameters() if p.requires_grad}
    if sum(p.numel() for p in trainable.values()) != 779329:
        raise ValueError("Different trainable consumer or receiver")
    optimizer = torch.optim.Adam(trainable.values(), lr=.0001)
    folder = HERE/"extension_learning"
    folder.mkdir(exist_ok=False)
    for name in ("fit", "development"):
        (folder/name).mkdir()
    updates = 0
    started = time.perf_counter()
    with h5py.File(HERE/"ant_activity_extension.h5", "r") as data, sdpa_kernel(SDPBackend.MATH):
        pairs = load_pairs(data, host)
        for i in FIT:
            panel = episode_pairs(data, host, i, pairs)
            if not panel:
                append(folder/"excluded.jsonl", dict(episode=i, reason="incomplete raw budget"))
                continue
            for root in ROOTS:
                optimizer.zero_grad(set_to_none=True)
                stats = defaultdict(list)
                for ids, codes, ep in panel:
                    row = backward_pair(model, ep, root, codes, pair_weight=1./len(panel))
                    for k, v in row.items():
                        stats[k].append(v)
                grad = nn.utils.clip_grad_norm_(trainable.values(), 1., error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                append(folder/"training.jsonl", dict(episode=i, raw=5*root, step=updates,
                       goal_count=2*len(panel), global_gradient=float(grad),
                       means={k:float(np.mean(v)) for k,v in stats.items()}))
            print(f"fit episode {i}, {updates} updates", flush=True)
            del panel, ep
        torch.save({k:p.detach().cpu() for k,p in trainable.items()}, folder/"trained.pt")
        for i in FIT + DEV:
            panel = episode_pairs(data, host, i, pairs)
            if not panel:
                continue
            sub = folder/("fit" if i in FIT else "development")
            for ids, codes, ep in panel:
                evaluate(model, ep, i, codes, sub, goal_ids=ids)
            print(f"terminal checkpoint scored episode {i}", flush=True)
            del panel, ep
    rows = join_predictions(folder)
    report = dict(updates=updates, goal_count=len(GOALS), fit_rows_source=list(FIT), dev_rows_source=list(DEV),
                  outcome_rows=rows, elapsed_seconds=time.perf_counter()-started,
                  peak_cuda_reserved=torch.cuda.max_memory_reserved(),
                  process_peak_wset=psutil.Process().memory_info().peak_wset)
    (folder/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
