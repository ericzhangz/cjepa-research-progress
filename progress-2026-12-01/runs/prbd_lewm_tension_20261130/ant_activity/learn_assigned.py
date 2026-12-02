"""Learn the existing native receiver on one assigned physical continuation per prefix."""
from collections import defaultdict
from pathlib import Path
import json
import time

import h5py
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from learn_declared_goals import load_pairs
from learn_factual import AntHost, FactualPilot, append
from read_fixed_candidates import public_prefix, RAW, ROOT
from tension import ActivityState


HERE = Path(__file__).resolve().parent
START = HERE/"extension_learning/trained.pt"
OUT = HERE/"assignment_learning"
FIT, DEV = tuple(range(50, 62)), tuple(range(62, 66))
GOALS = tuple(range(10, 42))
DRAW = np.random.default_rng(0).integers(0, 2, size=16).tolist()


def risk_terms(p0, p1, y, prior_hit, chosen):
    if chosen not in (0, 1):
        raise ValueError("Expected a fair binary action assignment")
    mean, gap = (p0+p1)/2, p0-p1
    signed = 2*(1-2*chosen)*(y-prior_hit)
    return (mean-y)**2, (gap**2-2*signed*gap)/4


def load_labels(split):
    episodes = FIT if split == "fit" else DEV
    rows = {}
    for line in (HERE/f"assignment_{split}.jsonl").read_text().splitlines():
        r = json.loads(line)
        i, g, a = r["episode"], r["goal"], r["plan"]
        if (i not in episodes or g not in GOALS or a not in (0, 1)
                or r["assigned_plan"] != DRAW[i-50] or (split == "fit" and a != DRAW[i-50])):
            raise ValueError("Outcome outside the locked physical split or assignment")
        if (i,g,a) in rows or (r["prior_hit"] and not r["success"]):
            raise ValueError("Duplicate row or impossible loss of cumulative success")
        rows[i,g,a] = r
    for i in {key[0] for key in rows}:
        allowed = (DRAW[i-50],) if split == "fit" else (0,1)
        for g in GOALS:
            past = {rows[i,g,a]["prior_hit"] for a in allowed}
            if len(past) != 1:
                raise ValueError("The two actions must share the same pre-assignment truth")
    return rows


def queries_for(host, prefix, group):
    queries = []
    for a in range(2):
        plan = group[f"plans/{a}"]
        cmds = plan["environment_actions"][:]
        if cmds.shape != (115,8) or not np.isfinite(cmds).all():
            raise ValueError("Missing physical control plan")
        packed = host.pack_actions(cmds[None]).expand(2,-1,-1)
        queries.append(dict(packed=torch.cat((prefix["packed"], packed),1)))
    return queries


def learn_one(pilot, prefix, queries, pairs, i, rows):
    a = DRAW[i-50]
    logs = defaultdict(list)
    for ids, goals, _ in pairs:
        y = goals.new_tensor([float(rows[i,g,a]["success"]) for g in ids])
        past = goals.new_tensor([float(rows[i,g,a]["prior_hit"]) for g in ids])
        _, z, gain, first_state = pilot.replay(prefix, ROOT, goals)
        probs = [pilot.forecast(q, ROOT, z, goals)[1] for q in queries]
        common, contrast = risk_terms(*probs, y, past, a)
        gc, = torch.autograd.grad(common.mean(), gain, retain_graph=True)
        gd, = torch.autograd.grad(contrast.mean(), gain, retain_graph=True)
        loss = (common+contrast).mean()
        first_grad, = torch.autograd.grad(loss, first_state, retain_graph=True)
        (loss/len(pairs)).backward()
        for k,v in dict(common=common.mean(), contrast=contrast.mean(),
                        last_gain_common_grad=gc.norm(), last_gain_contrast_grad=gd.norm(),
                        first_state_joint_grad=first_grad.norm()).items():
            logs[k].append(float(v.detach()))
    return {k:float(np.mean(v)) for k,v in logs.items()}


@torch.no_grad()
def assess(pilot, data, plans, pairs, rows, checkpoint):
    for i in DEV:
        if (i,GOALS[0],0) not in rows:
            continue
        record = data[f"episodes/{i}"]
        prefix = public_prefix(pilot.host, record)
        queries = queries_for(pilot.host, prefix, plans[f"episodes/{i}"])
        factual_controls = pilot.host.pack_actions(record["raw_actions"][:350][None]).expand(2,-1,-1)
        facts = []
        for rgb, body in zip(record["pixels"][ROOT+1:], record["proprio"][ROOT+1:]):
            facts.append(pilot.host.prepare_visual(np.stack((rgb,rgb)), np.stack((body,body))).base)
        physical_truth = torch.stack(facts,1)
        for ids, goals, _ in pairs:
            prior, _, _, _ = pilot.replay(prefix, ROOT-1, goals)
            _, z, _ = pilot.commit(prior, prefix, ROOT, goals)
            _, swapped, _ = pilot.commit(ActivityState(prior.value.flip(0)), prefix, ROOT, goals)
            _, late, _, _ = pilot.replay(prefix, ROOT, goals)
            torch.testing.assert_close(late,z,atol=0,rtol=0)
            raw = prefix["src"][ROOT].base
            arms = dict(full=z, no_prep=raw, exact_late=late, swapped_goal=z.flip(0),
                        swapped_old_state=swapped, F0=raw)
            entries = [dict(episode=i, goal=g, declared=g == 10+i-50, raw=RAW,
                            checkpoint=checkpoint, settled=bool(rows[i,g,0]["prior_hit"]),
                            outcomes=[bool(rows[i,g,a]["success"]) for a in range(2)],
                            predictions={}) for g in ids]
            for arm, public in arms.items():
                physical, _ = pilot.forecast(dict(packed=factual_controls), ROOT, public, goals,
                                              reference=arm == "F0")
                mse = (physical-physical_truth).square().mean(dim=(1,2))
                costs, probabilities = [], []
                for q in queries:
                    traj, prob = pilot.forecast(q, ROOT, public, goals, reference=arm == "F0")
                    cost = pilot.host.model.criterion(dict(
                        predicted_embed_0=torch.cat((public[:,None], traj),1)[:,None],
                        goal_embed_0=goals[:,None,None], cost_last_n=2))
                    costs.append(cost.flatten().tolist())
                    probabilities.append(prob.tolist())
                for k,row in enumerate(entries):
                    scores = dict(factual_mse=float(mse[k]), native_cost=[c[k] for c in costs])
                    if arm != "F0":
                        scores["probability"] = [p[k] for p in probabilities]
                    row["predictions"][arm] = scores
            for row in entries:
                if row["predictions"]["full"] != row["predictions"]["exact_late"]:
                    raise ValueError("Exact-late replay changed a query")
                append(OUT/"heldout.jsonl", row)


def main():
    rows = load_labels("fit")
    if not rows:
        raise ValueError("No physically validated single-execution training records")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    host = AntHost("cuda")
    host.enable_entry_adapter()
    pilot = FactualPilot(host).to(host.device).eval()
    fitted = torch.load(START, weights_only=True, map_location="cpu")
    if set(fitted) != {k for k,v in pilot.named_parameters() if v.requires_grad}:
        raise ValueError("Invalid starting model")
    pilot.load_state_dict(fitted, strict=False)
    pilot.requires_grad_(False)
    pilot.receiver.requires_grad_(True)
    params = list(pilot.receiver.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-4)
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()
    with h5py.File(HERE/"ant_activity_assignment.h5","r") as data, \
            h5py.File(HERE/"assigned_plans.h5","r") as plans, sdpa_kernel(SDPBackend.MATH):
        with h5py.File(HERE/"ant_activity_extension.h5","r") as catalog:
            pairs = load_pairs(catalog, host)
        for i in FIT:
            if (i,GOALS[0],DRAW[i-50]) not in rows:
                continue
            with torch.no_grad():
                prefix = public_prefix(host, data[f"episodes/{i}"])
                queries = queries_for(host, prefix, plans[f"episodes/{i}"])
            optimizer.zero_grad(set_to_none=True)
            log = learn_one(pilot,prefix,queries,pairs,i,rows)
            grad = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            append(OUT/"training.jsonl",dict(episode=i,assigned=DRAW[i-50],
                   gradient_before_clip=float(grad),**log))
            print(f"Learned from episode {i}",flush=True)
        path = OUT/"receiver.pt"
        torch.save(pilot.receiver.state_dict(), path)
        heldout = load_labels("dev")
        pilot.load_state_dict(fitted,strict=False)
        assess(pilot,data,plans,pairs,heldout,"before")
        pilot.receiver.load_state_dict(torch.load(path,weights_only=True,map_location=host.device))
        assess(pilot,data,plans,pairs,heldout,"after")
    (OUT/"run.json").write_text(json.dumps(dict(
        eligible_fit=sorted({k[0] for k in rows}),eligible_dev=sorted({k[0] for k in heldout}),
        parameters=sum(p.numel() for p in params),elapsed_seconds=time.perf_counter()-started,
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved()),indent=2))


if __name__ == "__main__":
    main()
