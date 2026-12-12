"""No training. Reweight the same 72 recorded FourRoom activities, including every actual decision."""
from itertools import permutations, product
from math import fsum, prod
from pathlib import Path
import json
import time

import torch

from general_jepa.evaluate_dual_clock_fourroom import load_checkpoint
from general_jepa.fourroom_full_activity import mixed_probabilities
from general_jepa.stateful_jepa import DualClockState
from general_jepa.train_dual_clock_fourroom_offline import ARCHIVE, OUT


KEYS = tuple(map("".join, product("AB", repeat=3)))  # initialization / real transitions / queries
DEST = OUT.parent / "native_activity_response_20261212"
SOURCES = (0, 1, 3, 7, 8, 11)


def check_commitments(ep):
    raw, block = 0, 0
    for d in ep["decisions"]:
        assert (d["raw_start"], d["block_index"]) == (raw, block)
        a = d["selected_index"]
        bank = d["candidates"]
        assert 0 <= a < len(bank)
        if ep["selection"] == "sample":
            assert torch.equal(d["probabilities"].view(-1), d["mixed_probabilities"].view(-1))
        else:
            assert ep["selection"] == "hard" and a == int(d["scores"].argmin())
            assert float(d["probabilities"][a]) == 1.0 and d["probabilities"].count_nonzero() == 1
        for j in range(min(2, bank.size(1))):
            item = ep["blocks"][block]
            assert item["raw_start"] == raw and torch.equal(item["action"], bank[a, j])
            command = d["candidate_commands"][a, j*5:(j+1)*5]
            assert torch.equal(command, item["issued_controls"])
            n = item["raw_end"] - raw
            assert 0 < n <= 5 and torch.equal(command[:n].clamp(-1, 1), item["actual_controls"])
            assert len(item["success"]) == n and not item["success"][:-1].any()
            raw, block = raw+n, block+1
            assert (item["observed"] is not None) == (n == 5)
            assert bool(item["success"][-1]) == (raw == ep["first_hit_raw"])
            if item["success"][-1]:
                break
            assert n == 5
        assert raw == d["raw_end"]
    assert (raw, block) == (ep["raw_steps"], len(ep["blocks"]))


def records(rnd):
    eps, rows = [], []
    for src in SOURCES:
        group = []
        for rep in range(4):
            path = ARCHIVE.parents[1] / f"round_{rnd}/episodes/source{src:02d}_repeat{rep}.pt"
            ep = torch.load(path, map_location="cpu", weights_only=True)["episode"]
            assert (ep["source"], ep["repeat"], ep["selection"]) == (src, rep, "sample")
            assert ep["sampling_seed"] == 100000 + 10000*rnd + 16*src + rep
            assert ep["cost"] == int(not ep["success"]) and not ep["planner_warm_start"]
            assert ep["raw_steps"] == (ep["first_hit_raw"] if ep["success"] else 210)
            assert ep["raw_steps"] == ep["decisions"][-1]["raw_end"]
            check_commitments(ep)
            group.append(ep)
        eps.extend(group)
        for ep in group:
            other = fsum(e["cost"] for e in group if e is not ep) / 3
            rows.append(dict(source=src, repeat=ep["repeat"], failed=ep["cost"],
                             loo=other, raw_steps=ep["raw_steps"], decisions=[]))
    return eps, rows


@torch.no_grad()
def replay(rnd, models, device, ref):
    eps, rows = records(rnd)
    alive = list(range(len(eps)))
    anchor = torch.stack([ep["initial_anchor"] for ep in eps]).to(device)
    goal = torch.stack([ep["goal"] for ep in eps]).to(device)
    init = {i: model.initial(anchor, goal).hidden for i, model in models.items()}
    hidden = {i+t: init[i] for i, t in product("AB", repeat=2)}
    previous, n_ref, s_diff, p_diff = 0, 0, 0., 0.
    for k in range(max(len(e["decisions"]) for e in eps)):
        idx = [j for j, r in enumerate(alive) if k < len(eps[r]["decisions"])]
        alive = [alive[j] for j in idx]
        goal, anchor = goal[idx], anchor[idx]
        hidden = {key: value[idx] for key, value in hidden.items()}
        dec = [eps[r]["decisions"][k] for r in alive]
        t = dec[0]["block_index"]
        n = len(alive)
        assert all(d["block_index"] == t and d["raw_start"] == 5*t for d in dec)
        # Only complete previous commitments can have a later choice. Terminal data never enter a query.
        for b in range(previous, t):
            blocks = [eps[r]["blocks"][b] for r in alive]
            a = torch.stack([block["action"] for block in blocks]).to(device)
            y = torch.stack([block["observed"] for block in blocks]).to(device)
            for transition, model in models.items():
                h = torch.cat([hidden[i+transition] for i in "AB"])
                root = DualClockState(h, anchor.repeat(2, 1), 1+2*b)
                pending = model.prior(root, a.repeat(2, 1), goal.repeat(2, 1))
                next_state = model.receive(pending, y.repeat(2, 1))
                assert torch.equal(next_state.anchor, y.repeat(2, 1))
                hidden["A"+transition], hidden["B"+transition] = next_state.hidden.chunk(2)
            anchor = y
        previous = t
        bank = torch.stack([d["candidates"] for d in dec]).to(device)
        temp = min(2, bank.shape[2]) * goal.shape[-1]
        assert all(d["temperature"] == temp and d["native_index"] == 0 for d in dec)
        h4 = torch.cat(list(hidden.values()))
        root = DualClockState(h4, anchor.repeat(4, 1), 1+2*t)
        scores = {}
        for query, model in models.items():
            pred = model.rollout(root, bank.repeat(4, 1, 1, 1), goal.repeat(4, 1))
            ss = (pred[:, :, -2:] - goal.repeat(4, 1)[:, None, None]).square().sum((-1, -2))
            assert torch.isfinite(ss).all()
            for it, values in zip(hidden, ss.cpu().split(n), strict=True):
                scores[it+query] = values
        for j, (r, d) in enumerate(zip(alive, dec, strict=True)):
            a = d["selected_index"]
            logged = d["probabilities"]
            assert torch.all(logged > 0) and abs(float(logged.sum())-1) < 1e-5
            assert torch.allclose(mixed_probabilities(d["scores"], 0, temp), logged, atol=1e-6, rtol=1e-6)
            mu = float(logged[a].double()/logged.double().sum())
            probs = {}
            for key, s in scores.items():
                p = mixed_probabilities(s[j], 0, temp).double()
                probs[key] = float(p[a]/p.sum())
                if not k:
                    assert abs(probs[key]-probs[key[0]+"A"+key[2]]) < 1e-6
            row = rows[r]
            if rnd == 1 and t == 22 and row["source"] in (7, 11):
                reference = ref[row["source"], row["repeat"]]
                for pair, entry in reference.items():
                    key = pair[1]+pair[1]+pair[0]
                    n_ref += 1
                    s_diff = max(s_diff, float((scores[key][j]-torch.tensor(entry["score"])).abs().max()))
                    p_diff = max(p_diff, abs(probs[key]-entry["selected_probability"]))
            row["decisions"].append(dict(raw=5*t, selected=a, mu=mu, probability=probs))
    assert all(len(row["decisions"]) == len(e["decisions"]) for row, e in zip(rows, eps))
    assert n_ref == (32 if rnd == 1 else 0) and s_diff < 0.01 and p_diff < 1e-5, (n_ref, s_diff, p_diff)
    return rows, dict(referenced_menus=n_ref, max_score_error=s_diff, max_probability_error=p_diff)


def decomposition(values):
    delta = values["AAA"]-values["BBB"]
    effects = [0.] * 3
    for order in permutations(range(3)):
        label = list("BBB")
        for i in order:
            old = values["".join(label)]
            label[i] = "A"
            effects[i] += (values["".join(label)] - old)/6
    assert abs(fsum(effects)-delta) < 1e-11
    return dict(A_minus_B=delta, initial=effects[0], interaction=effects[1], query=effects[2], raw=values)


def stats(rows):
    metrics = {k: {} for k in ("whole_loo", "whole_cost", "whole_minus_one", "slope_loo", "raw110_loo")}
    weights = {}
    for key in KEYS:
        ratios = [[d["probability"][key]/d["mu"] for d in row["decisions"]] for row in rows]
        w = [prod(r) for r in ratios]
        slope = [fsum(v-1 for v in r) for r in ratios]
        at110 = [fsum(v-1 for v, d in zip(r, row["decisions"]) if d["raw"]==110)
                 for r, row in zip(ratios, rows)]
        c = [r["failed"] for r in rows]
        adv = [r["failed"]-r["loo"] for r in rows]
        for name, baseline_cost, weight in (("whole_loo", adv, [v-1 for v in w]),
                                             ("whole_cost", c, [v-1 for v in w]),
                                             ("whole_minus_one", [x-1 for x in c], [v-1 for v in w]),
                                             ("slope_loo", adv, slope), ("raw110_loo", adv, at110)):
            metrics[name][key] = fsum(x*z for x,z in zip(baseline_cost, weight, strict=True))/len(rows)
        weights[key] = dict(mean=fsum(w)/len(w), min=min(w), max=max(w),
                            ess=fsum(w)**2/fsum(p*p for p in w))
    return dict(episodes=len(rows), choices=sum(len(r["decisions"]) for r in rows),
                wins=sum(1-int(r["failed"]) for r in rows), weights=weights,
                **{name: decomposition(v) for name, v in metrics.items()})


def main():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(0.50)
    start = time.perf_counter()
    models = {}
    for name, arm in zip("AB", ("task", "physical")):
        model, kind = load_checkpoint(OUT/f"fourroom_dual_{arm}_checkpoint.pt", device)
        assert kind == "dual"
        models[name] = model.requires_grad_(False)
    raw = json.loads((OUT/"FOURROOM_OFFLINE_CHECKPOINT_CROSS.json").read_text(encoding="utf-8"))
    ref = {(r["source"],r["repeat"]):r["combinations"] for r in raw["rows"]}
    runs = []
    for rnd in (1,2,3):
        rows, check = replay(rnd, models, device, ref)
        panel = stats(rows)
        groups = {src:stats([r for r in rows if r["source"] == src]) for src in SOURCES}
        if rnd == 1:
            assert abs(panel["raw110_loo"]["A_minus_B"]*3-raw["total_delta"]) < 1e-5
        runs.append(dict(round=rnd, verification=check, panel=panel, groups=groups, episodes=rows))
        print(rnd, check, panel["choices"], panel["whole_loo"], flush=True)
    result = dict(order=["initial","interaction","query"], device=device, pytorch=torch.__version__,
                  seconds=time.perf_counter()-start, allocated_bytes=(torch.cuda.max_memory_allocated()
                  if device=="cuda" else None), runs=runs)
    (DEST/"RECORDED_ACTIVITY.json").write_text(json.dumps(result, allow_nan=False, separators=(",",":"))+"\n",
                                                encoding="utf-8")
    print("done", result["seconds"], result["allocated_bytes"])


if __name__ == "__main__":
    main()
