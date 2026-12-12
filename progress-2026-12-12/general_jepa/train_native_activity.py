"""One frozen FourRoom study of shared, query-only and equal-parameter native computation."""

import json
import math
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.audit_recorded_activity import DEST, OUT, records
from general_jepa.fourroom_activity_tree_data import save_pt
from general_jepa.full_activity_adjoint import logged_clock_objective
from general_jepa.stateful_jepa import DualClockJEPA
from general_jepa.train_ant_activity_tree import CLIP_NORM, GROUNDING_WEIGHT, LEARNING_RATE
from general_jepa.train_fourroom_full_activity import copy_parameters, model_parameters
from general_jepa.train_standard_ant_activity import load_training_host, write_json


STUDY = DEST / "learning"
ARMS = ("shared", "query", "static", "shared_phys", "query_phys")
BATCHES = ((0, 1, 7), (3, 8, 11))


def setup():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.70)
    return torch.device("cuda", torch.cuda.current_device())


def batch_data():
    batches = []
    for rnd in (1, 2):
        eps, _ = records(rnd)
        for sources in BATCHES:
            chosen = [ep for ep in eps if ep["source"] in sources]
            assert len(chosen) == 12
            batches.append((rnd, chosen))
    return batches


def initialize(arm, device):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(0)
    host = load_training_host("fourroom", device)
    scope = arm.removesuffix("_phys")
    rank = 5 if scope == "static" else 4
    model = DualClockJEPA(host, 192, lora_rank=rank, mix_scope=scope).eval()
    base = torch.load(OUT/"fourroom_dual_physical_checkpoint.pt", map_location="cpu", weights_only=True)
    assert base["mechanism"] == "dual" and base["task"] == "fourroom"
    old = base["parameters"]
    params = model_parameters(model)
    assert sum(p.numel() for p in params.values()) == 62784
    assert set(old) == {k for k in params if not k.endswith(".mix")}
    with torch.no_grad():
        for k, p in params.items():
            if k.endswith(".mix"):
                assert p.count_nonzero() == 0
            elif rank == 5 and k.endswith(".up"):
                p[:, :4].copy_(old[k])
                assert p[:, 4].count_nonzero() == 0
            elif rank == 5 and k.endswith(".down"):
                p[:4].copy_(old[k])
                assert p[4].norm() > 0
            else:
                p.copy_(old[k])
    return model


def details(info, eps, rnd):
    w = info["weights"]
    adv = info["advantages"]
    info["trajectories"] = [
        dict(round=rnd, source=ep["source"], repeat=ep["repeat"], failed=ep["cost"],
             first_hit_raw=ep["first_hit_raw"], decisions=len(ep["decisions"]),
             weight=weight, advantage=a, contribution=a*(weight-1)/len(eps))
        for ep, weight, a in zip(eps, w, adv, strict=True)]
    info.update(ess=sum(w)**2/sum(x*x for x in w), active=sum(a != 0 for a in adv),
                actual_mse=info["actual_sse"]/info["actual_count"],
                probe_mse=info["probe_sse"]/info["probe_count"])
    return info


@torch.no_grad()
def measure(model, batches):
    results = []
    for rnd, eps in batches:
        _, _, _, info = logged_clock_objective(model, eps, recompute=False)
        results.append(details(info, eps, rnd))
    w = [x for b in results for x in b["weights"]]
    return dict(batches=results, activity=math.fsum(b["activity"] for b in results)/len(results),
                actual=sum(b["actual_sse"] for b in results)/sum(b["actual_count"] for b in results),
                probes=sum(b["probe_sse"] for b in results)/sum(b["probe_count"] for b in results),
                ess=sum(w)**2/sum(x*x for x in w), max_weight=max(w), min_weight=min(w))


def norms(grads):
    return float(torch.stack([g.detach().double().square().sum() for g in grads]).sum().sqrt())


def update(model, optim, episodes, rnd, with_activity):
    torch.cuda.synchronize()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    named = model_parameters(model)
    ps = tuple(named.values())
    before = [p.detach().clone() for p in ps]
    optim.zero_grad(set_to_none=True)
    act, phys, initial, stats = logged_clock_objective(model, episodes)
    if with_activity:
        *ga, root = torch.autograd.grad(act, (*ps, initial), retain_graph=True)
        if not torch.isfinite(root).all():
            raise FloatingPointError("Nonfinite credit at initialization")
        root_norm = norms([root])
    else:
        ga, root_norm = [torch.zeros_like(p) for p in ps], 0.
    gp = torch.autograd.grad(phys, ps)
    for p, a, g in zip(ps, ga, gp, strict=True):
        p.grad = a + GROUNDING_WEIGHT*g
    if not torch.stack([torch.isfinite(v).all() for v in (*ga, *gp)]).all():
        raise FloatingPointError("Nonfinite gradient component")
    norm = float(torch.nn.utils.clip_grad_norm_(ps, CLIP_NORM, error_if_nonfinite=True))
    optim.step()
    if not torch.stack([torch.isfinite(v).all() for v in ps]).all():
        raise FloatingPointError("Nonfinite update")
    changes = [p.detach()-old for p,old in zip(ps, before, strict=True)]
    cols = [i for i,n in enumerate(named) if n.endswith(".mix")]
    per_parameter = {n: dict(activity=float(a.norm()), grounding=float(g.norm()), update=float(d.norm()))
                     for n, a, g, d in zip(named, ga, gp, changes, strict=True)}
    stats.update(activity_l2=norms(ga), grounding_l2=norms(gp), initial_activity_l2=root_norm,
                 preclip=norm, update_l2=norms(changes), parameters=per_parameter,
                 mix_activity_l2=norms([ga[i] for i in cols]) if cols else None,
                 mix_parameter_l2=norms([ps[i] for i in cols]) if cols else None)
    torch.cuda.synchronize()
    stats.update(seconds=time.perf_counter()-started, peak_bytes=torch.cuda.max_memory_allocated())
    return details(stats, episodes, rnd)


def fit(arm, batches, device, warm):
    began = time.perf_counter()
    model = initialize(arm, device)
    with_activity = not arm.endswith("_phys")
    ps = model_parameters(model)
    optim = torch.optim.AdamW(ps.values(), lr=LEARNING_RATE)
    folder = STUDY / arm
    folder.mkdir(exist_ok=True)
    start = measure(model, batches)
    errors = []
    for batch in start["batches"]:
        for row in batch["trajectories"]:
            key = row["round"], row["source"], row["repeat"]
            errors.append(abs(row["weight"]-warm[key]))
    if max(errors) > 2e-5:
        raise ValueError(f"Initial policy does not reproduce B, max trajectory weight error {max(errors)}")
    print(arm, "B check", max(errors), "initial activity", start["activity"], flush=True)
    updates = []
    for step, (rnd, eps) in enumerate(batches, 1):
        path = folder / f"step{step}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert (saved["arm"], saved["step"]) == (arm, step)
            copy_parameters(model, saved["parameters"])
            optim.load_state_dict(saved["optimizer"])
            info = saved["record"]
        else:
            info = update(model, optim, eps, rnd, with_activity)
            save_pt(path, dict(task="fourroom", mechanism="dual", mix_scope=model.mix_scope,
                               lora_rank=model.lora_rank, arm=arm, step=step, record=info,
                               parameters={n:p.detach().cpu() for n,p in ps.items()}, optimizer=optim.state_dict()))
        updates.append(info)
        write_json(folder/"updates.json", updates)
        print(arm, step, {k:info[k] for k in ("activity", "grounding", "activity_l2", "mix_activity_l2",
                                              "update_l2", "ess", "seconds", "peak_bytes")}, flush=True)
    final = measure(model, batches)
    result = dict(arm=arm, parameters=sum(p.numel() for p in ps.values()), seed=0,
                  learning_rate=LEARNING_RATE, clip=CLIP_NORM, grounding=GROUNDING_WEIGHT,
                  protocol="PROTOCOL.md", max_weight_error_from_B=max(errors),
                  initial=start, steps=updates, final=final, elapsed=time.perf_counter()-began)
    write_json(folder/"fit.json", result)
    print(arm, "final", {k:v for k,v in final.items() if k != "batches"}, flush=True)


def main():
    device = setup()
    batches = batch_data()
    archive = json.loads((DEST/"RECORDED_ACTIVITY.json").read_text(encoding="utf-8"))
    warm = {(run["round"], ep["source"],ep["repeat"]):
            math.prod(d["probability"]["BBB"]/d["mu"] for d in ep["decisions"])
            for run in archive["runs"][:2] for ep in run["episodes"]}
    assert len(warm) == 48
    with sdpa_kernel(SDPBackend.MATH):
        for arm in ARMS:
            if not (STUDY/arm/"fit.json").exists():
                fit(arm, batches, device, warm)


if __name__ == "__main__":
    main()
