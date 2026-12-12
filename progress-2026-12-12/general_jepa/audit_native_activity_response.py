"""Frozen FourRoom replay. No optimiser, parameter updates, environment or new decisions."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from general_jepa.evaluate_dual_clock_fourroom import load_checkpoint
from general_jepa.fourroom_full_activity import mixed_probabilities
from general_jepa.train_dual_clock_fourroom_offline import ARCHIVE, OUT, archive

RESULT = Path(__file__).parent / "results/native_activity_response_20261212"


def prefix_census():
    """Count each within-round pair only at its first different commitment."""
    pairs, groups = [], []
    for rnd in (1, 2, 3):
        folder = ARCHIVE.parents[1] / f"round_{rnd}/episodes"
        for source in (0, 1, 3, 7, 8, 11):
            group = []
            for repeat in range(4):
                p = folder / f"source{source:02d}_repeat{repeat}.pt"
                ep = torch.load(p, map_location="cpu", weights_only=True)["episode"]
                assert (ep["source"], ep["repeat"], ep["selection"]) == (source, repeat, "sample")
                assert ep["cost"] == int(not ep["success"])
                group.append(ep)
            assert len({ep["sampling_seed"] for ep in group}) == 4
            groups.append(dict(round=rnd, source=source, costs=[ep["cost"] for ep in group]))
            for left, right in combinations(group, 2):
                assert all(torch.equal(left[key], right[key]) for key in ("initial_anchor", "goal"))
                row = dict(round=rnd, source=source, repeats=[left["repeat"], right["repeat"]],
                           costs=[left["cost"], right["cost"]], first_distinct_raw=None)
                for x, y in zip(left["decisions"], right["decisions"]):
                    assert (x["raw_start"], x["block_index"]) == (y["raw_start"], y["block_index"])
                    if not all(torch.equal(x[key], y[key]) for key in ("candidates", "probabilities")):
                        row["unmatched_at_raw"] = x["raw_start"]
                        break
                    a, b = x["selected_index"], y["selected_index"]
                    first = x["block_index"]
                    if a != b:
                        ca = x["candidate_commands"][a, :10].clamp(-1, 1)
                        cb = y["candidate_commands"][b, :10].clamp(-1, 1)
                        assert not torch.equal(ca, cb)
                        row.update(first_distinct_raw=x["raw_start"], chosen=[a, b])
                        break
                    lstop = first + (x["raw_end"] - x["raw_start"] + 4) // 5
                    assert x["raw_end"] == y["raw_end"]
                    for i in range(first, lstop):
                        u, v = left["blocks"][i], right["blocks"][i]
                        assert all(torch.equal(u[k], v[k]) for k in ("action", "actual_controls"))
                        for k in ("observed", "hidden_after"):
                            assert (u[k] is None and v[k] is None) or torch.equal(u[k], v[k])
                else:
                    assert left["cost"] == right["cost"]
                pairs.append(row)
    counts = Counter((p["first_distinct_raw"], p["costs"][0] != p["costs"][1]) for p in pairs)
    table = [dict(raw=t, pairs=counts[t, True]+counts[t, False], unequal_cost=counts[t, True])
             for t in sorted({s for s, _ in counts}, key=lambda k: -1 if k is None else k)]
    return dict(episodes=4*len(groups), groups=groups, first_fork=table, pairs=pairs)


class Instrument:
    """Local forward hooks on the existing native calls, removed on exit."""
    def __init__(self, model):
        self.layers = model.native.transformer.layers
        assert len(self.layers) == 4 and model.memory_tokens == 2
        self.work = [None] * 4
        self.rows = [[] for _ in self.layers]
        self.capture = False
        self.public = True
        self.hooks = []
        # Separate copies only to decompose the differential at the shared zero point.
        zero = model.roles.new_zeros
        self.p = zero((4, 4, 4, 192), requires_grad=True)
        self.q = zero((4, 4, 4, 192), requires_grad=True)
        self.bq = zero((4, 1152, 4), requires_grad=True)

    def __enter__(self):
        for i, layer in enumerate(self.layers):
            def before(block, inputs, i=i):
                self.work[i] = block.norm1(inputs[0][:, :2]).mean(dim=1)

            def after(linear, inputs, out, i=i):
                # LeWM expands the same action condition to every row.
                x = inputs[0][:, 0]
                r = self.work[i]
                a = F.linear(x, linear.down)
                if self.capture:
                    assert torch.equal(inputs[0], x[:, None].expand_as(inputs[0]))
                    self.rows[i].append((x.detach(), r.detach(), a.detach()))
                c = self.p if self.public else self.q
                mix = F.linear(r, c[i].flatten(0, 1)).view(-1, 4, 4)
                effect = F.linear((mix @ a.unsqueeze(-1)).squeeze(-1), linear.up)
                if not self.public:
                    effect = effect + F.linear(a, self.bq[i])
                return out + effect[:, None]
            self.hooks.append(layer.register_forward_pre_hook(before))
            self.hooks.append(layer.adaLN_modulation[-1].register_forward_hook(after))
        return self

    def __exit__(self, *_):
        for h in self.hooks:
            h.remove()


def replay(model, packet, ins=None):
    ep, d, baseline = packet
    dtype = model.roles.dtype
    goal = ep["goal"][None].to(dtype)
    if ins is not None:
        ins.public = True
    s = model.initial(ep["initial_anchor"][None].to(dtype), goal)
    incoming = []
    for block in ep["blocks"][:d["block_index"]]:
        pending = model.prior(s, block["action"][None].to(dtype), goal)
        actual = block["observed"][None].to(dtype)
        incoming.append((pending.prediction-actual).square().mean())
        s = model.receive(pending, actual)
        assert torch.equal(s.anchor, actual)
    if ins is not None:
        ins.public = False
    original = s.hidden.detach().clone()
    pred = model.rollout(s, d["candidates"][None].to(dtype), goal)[0]
    assert torch.equal(original, s.hidden)
    scores = (pred[:, -2:] - goal).square().sum((-2, -1))
    probe = (pred[d["probe_indices"]] - d["probe_observations"].to(dtype)).square().mean(-1)
    idx = d["selected_index"]
    pi = mixed_probabilities(scores, d["native_index"], d["temperature"])
    estimate = (ep["cost"]-baseline)*pi[idx]/d["probabilities"][idx]
    return scores, probe.flatten(), torch.stack(incoming), estimate


@torch.no_grad()
def layer_geometry(ins):
    metrics = []
    for l, calls in enumerate(ins.rows):
        layer = ins.layers[l].adaLN_modulation[-1]
        x, r, a = [torch.cat(items) for items in zip(*calls)]
        old = layer.base.weight + layer.up @ layer.down
        u, s, _ = torch.linalg.svd(old, full_matrices=False)
        assert s[-1] > 1e-12*s[0]
        b_perp = layer.up - u @ (u.T @ layer.up)
        features = (a[:, :, None]*r[:, None, :]).flatten(1)
        affine = torch.cat((torch.ones_like(x[:, :1]), x), dim=-1)
        # Project off all original action features, including the intercept.
        ux, sx, _ = torch.linalg.svd(affine, full_matrices=False)
        assert sx[-1] > 1e-12*sx[0]
        residual = features - ux @ (ux.T @ features)
        sr = torch.linalg.svdvals(residual)
        metrics.append(dict(layer=l+1, calls_with_batch_rows=len(x),
                            original_smin_smax=float(s[-1]/s[0]),
                            b_outside_fraction=float(b_perp.norm()/layer.up.norm()),
                            b_outside_singular_values=torch.linalg.svdvals(b_perp).tolist(),
                            affine_smin_smax=float(sx[-1]/sx[0]),
                            product_residual_fraction=float(residual.norm()/features.norm()),
                            product_residual_rank_1e_10=int((sr > sr[0]*1e-10).sum()),
                            product_residual_top4=sr[:4].tolist()))
    return metrics


def image_test(x, target, witness=None):
    # Whiten each observable by its old derivative norm. Project in output
    # space. No parameters from this linear algebra are used in a model.
    norm = x.norm(dim=1, keepdim=True)
    assert norm.min() > 0
    x, y = x/norm, target/norm
    assert y.norm() > 0
    u, s, vt = torch.linalg.svd(x, full_matrices=False)
    ranks = {}
    for tol in (1e-6, 1e-8, 1e-10):
        k = int((s > tol*s[0]).sum())
        unmatched = (y - u[:, :k] @ (u[:, :k].T @ y)).norm()/y.norm()
        ranks[str(tol)] = dict(rank=k, fraction_outside=float(unmatched))
    # Reproduce one deterministic perturbation with the actual old Jacobian.
    direction = torch.cos(torch.arange(y.shape[1], dtype=y.dtype))
    v = y @ direction
    p = vt[:k].T @ ((u[:, :k].T @ v)/s[:k])
    if witness is not None:
        # Move the first root's non-native measured score contrast, and
        # prescribe zero first-order motion for *all* other reported scalars.
        basis = norm.new_zeros(len(x))
        basis[witness["row"]] = 1.
        delta = vt[:k].T @ ((u[:, :k].T @ (basis/norm[:, 0]))/s[:k])
        witness["delta"] = delta
        witness["max_linear_residual"] = float(((x @ delta)*norm[:, 0]-basis).abs().max())
    return dict(observables=x.shape[0], parameters=x.shape[1], rank_by_cutoff=ranks,
                smin_smax=float(s[-1]/s[0]), singular_values=s.tolist(),
                check_relative_error=float((x @ p - v).norm()/v.norm()),
                check_solution_l2_per_unit_direction=float(p.norm()/direction.norm()))


def verify_direction(model, packet, ins):
    def observed():
        scores, probe, prefix, _ = replay(model, packet, ins)
        return torch.cat((scores[1:]-scores[:1], probe, prefix))

    values = observed()
    measure = torch.cos(torch.arange(values.numel(), dtype=values.dtype))
    left, right = torch.autograd.grad(values @ measure, (ins.p, ins.q))
    direction = torch.cos(torch.arange(ins.p.numel(), dtype=values.dtype)).view_as(ins.p)
    derivative = float(((left+right)*direction).sum())
    with torch.no_grad():
        step = 1e-4
        for c in (ins.p, ins.q):
            c.copy_(direction*step)
        upper = observed()
        for c in (ins.p, ins.q):
            c.copy_(-direction*step)
        lower = observed()
        for c in (ins.p, ins.q):
            c.zero_()
        diff = float((upper-lower) @ measure/(2*step))
    relative = abs(diff-derivative)/max(abs(diff), abs(derivative), 1e-14)
    assert relative < 1e-5, (diff, derivative, relative)
    return dict(ad_joint=derivative, public=float((left*direction).sum()),
                private=float((right*direction).sum()), central=diff,
                step=step, relative_error=relative)


@torch.no_grad()
def check_finite(model, packets, ins, params, record):
    """One signed finite-difference test, no optimizer and no fitting to costs."""
    def outputs():
        items = [replay(model, pkt, ins)[:3] for pkt in packets]
        return [torch.cat(q) for q in zip(*[(s[1:]-s[:1], p, f) for s, p, f in items])]

    v = record.pop("delta")
    pieces = v.split([p.numel() for p in params])
    originals = [p.clone() for p in params]
    ref = outputs()
    step = 1e-3
    perturbed = []
    try:
        for sign in (1., -1.):
            for p, orig, t in zip(params, originals, pieces, strict=True):
                p.copy_(orig+sign*step*t.view_as(orig))
            perturbed.append(outputs())
    finally:
        for p, orig in zip(params, originals, strict=True):
            p.copy_(orig)
    assert all(torch.equal(p, orig) for p, orig in zip(params, originals))
    plus, minus = perturbed
    target = torch.zeros_like(ref[0])
    target[record["row"]] = 1.
    err = [float(((a-b)/(2*step)-d).abs().max()) for a, b, d in
           zip(plus, minus, [target, torch.zeros_like(ref[1]), torch.zeros_like(ref[2])])]
    record.update(step=step, direction_norm=float(v.norm()), forward_change=float(
        (plus[0]-ref[0])[record["row"]]), max_forward_probe_shift=float((plus[1]-ref[1]).abs().max()),
        max_forward_prefix_shift=float((plus[2]-ref[2]).abs().max()), max_central_derivative_errors=err)
    return record


def derivatives(model, packets, ins):
    old = [p for p in model.parameters() if p.requires_grad]
    sets = {"scores": [], "probes": [], "prefix": []}
    raw = []
    ins.capture = True
    for packet in packets:
        started = time.perf_counter()
        ep, d, _ = packet
        scores, probe, prefix, estimate = replay(model, packet, ins)
        contrasts = scores[1:]-scores[:1]
        row = dict(source=ep["source"], repeat=ep["repeat"], scores=scores.detach().tolist(),
                   probes=d["probe_indices"].tolist(), probe_mse=probe.detach().tolist(),
                   prefix_mse=prefix.detach().tolist(), old_estimate=float(estimate.detach()))
        for key, values in zip(sets, (contrasts, probe, prefix)):
            data = []
            for val in values.unbind():
                grads = torch.autograd.grad(val, old+[ins.p, ins.q, ins.bq],
                                            retain_graph=True, allow_unused=True)
                assert all(g is not None for g in grads[:-3])
                assert grads[-3] is not None
                if key == "prefix":
                    assert grads[-1] is None and grads[-2] is None
                else:
                    assert all(g is not None for g in grads[-2:])
                data.append(tuple(torch.cat([g.flatten() for g in part])
                                  for part in (grads[:-3], grads[-3:-2], grads[-2:-1], grads[-1:])
                                  if part[0] is not None))
            mats = tuple(torch.stack(items) for items in zip(*data))
            assert all(t.isfinite().all() for t in mats)
            sets[key].append(mats)
        raw.append(row)
        print("archive", ep["source"], ep["repeat"], "seconds", round(time.perf_counter()-started, 2),
              flush=True)
    ins.capture = False
    parts = {k: [torch.cat(items) for items in zip(*x)] for k, x in sets.items()}
    # Two identical initial committed segments in source 7, each two blocks.
    duplicates = []
    for i, j in ((0, 3), (1, 2)):
        for b in (0, 1):
            idx, jdx = 22*i+b, 22*j+b
            v = parts["prefix"][0]
            error = float((v[idx]-v[jdx]).abs().max())
            assert error == 0 and raw[i]["prefix_mse"][b] == raw[j]["prefix_mse"][b]
            duplicates.append(dict(source=7, repeats=[i,j], raw_start=b*5, max_error=error))
    result, checks = {}, {}
    first = next(b for b in raw[0]["probes"] if b != 0)
    for keys in (["scores"], ["scores", "probes"], ["scores", "probes", "prefix"]):
        def collect(i):
            return torch.cat([parts[k][i] for k in keys])
        label = "+".join(keys)
        with_all = "prefix" in keys
        rec = dict(row=first-1, candidate=first)
        result[label] = dict(old_shared=image_test(collect(0), collect(1), rec if with_all else None))
        if with_all:
            checks["old_shared"] = check_finite(model, packets, ins, old, rec)
        if "prefix" not in keys:
            with_probe = "probes" in keys
            result[label]["old_private_up_only"] = image_test(collect(3), collect(1), rec if with_probe else None)
            if with_probe:
                checks["old_private_up_only"] = check_finite(model, packets, ins, [ins.bq], rec)
    return dict(rows=raw, tests=result, layers=layer_geometry(ins), duplicates=duplicates, finite=checks)


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    census = prefix_census()
    print("first forks", census["first_fork"], flush=True)
    model, mechanism = load_checkpoint(OUT/"fourroom_dual_physical_checkpoint.pt", "cpu")
    assert mechanism == "dual"
    packets = archive()
    bb = json.loads((OUT/"FOURROOM_OFFLINE_CHECKPOINT_CROSS.json").read_text(encoding="utf-8"))["rows"]
    with torch.no_grad(), Instrument(model) as ins:
        max_diff = 0.
        for row, packet in zip(bb, packets, strict=True):
            assert (packet[0]["source"], packet[0]["repeat"]) == (row["source"], row["repeat"])
            scores = replay(model, packet, ins)[0]
            ref = torch.tensor(row["combinations"]["BB"]["score"])
            max_diff = max(max_diff, float((scores-ref).abs().max()))
        assert max_diff == 0., max_diff
    print("maximum score difference from BB", max_diff, flush=True)
    # The released encoder explicitly casts packed actions to FP32.
    # Keep that frozen encoder in FP32. Promote its output at the boundary.
    model.double()
    model.host.model.action_encoder.float()
    model.host.model.action_embed.float()
    h = model.host.model.action_embed.register_forward_hook(lambda _m, _a, out: out.double())
    try:
        with Instrument(model) as ins:
            verification = verify_direction(model, packets[0], ins)
            print("combined differential", verification, flush=True)
            report = derivatives(model, packets, ins)
    finally:
        h.remove()
    report.update(terminal_prefix_census=census, zero_mismatch=max_diff,
                  shared_differential=verification, seconds=time.perf_counter()-started,
                  pytorch=torch.__version__, python=sys.version, device="cpu", threads=torch.get_num_threads())
    (RESULT/"REPLAY.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("done", report["seconds"], flush=True)


if __name__ == "__main__":
    main()
