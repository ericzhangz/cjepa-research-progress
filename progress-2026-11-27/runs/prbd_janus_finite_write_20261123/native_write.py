"""Matrix-free finite assimilation; one factual arrival, one native chart, no weights updated."""
import math
import time

import torch


def issue(op, window, m):
    return op.issue(window, m.expand(-1, -1, window.shape[1] * op.patches, -1))[0]


def receipt_observation(op, window, observation, space):
    if space == "public":
        return observation
    if space == "recoded":
        return op.values(op.append(window, observation, window[:, -1, 0, -10:]))
    raise ValueError(f"unknown receipt space {space!r}")


def write(op, window, actual, m, *, space="recoded"):
    """Return committed state and diagnostics. Per-root solver; m is [1, nhead, 1, dhead]."""
    if m.shape[0] != 1 or m.shape[2] != 1 or window.shape[0] != 1:
        raise ValueError("one factual root per solve")
    sync = (lambda: torch.cuda.synchronize(m.device)) if m.is_cuda else (lambda: None)
    sync()
    start = time.perf_counter()
    def source(x):
        issued = op.canonical_obs(issue(op, window, x))
        return receipt_observation(op, window, issued, space), issued

    with torch.no_grad():
        target = receipt_observation(op, window, actual, space)
    with torch.enable_grad():
        x = m.detach().requires_grad_(True)
        g, f = source(x)
        e = (target - g).detach()
        # Reuse the same linearization for all iterations. Differentiate the
        # reverse product wrt its cotangent to get forward Jv. No full J.
        dummy = torch.zeros_like(g, requires_grad=True)
        jt_dummy, = torch.autograd.grad(g, x, dummy, create_graph=True, retain_graph=True)
        def forward(v):
            return torch.autograd.grad(jt_dummy, dummy, v, retain_graph=True)[0].detach()
        def reverse(w):
            return torch.autograd.grad(g, x, w, retain_graph=True)[0].detach()
        def normal(v):
            return v + reverse(forward(v))
        rhs = reverse(e)
        u = torch.zeros_like(x)
        r = rhs.clone()
        p = r.clone()
        rr = r.double().square().sum().item()
        rr0 = rr
        steps = 0
        while rr > rr0 * 1e-6 and steps < 160:
            ap = normal(p)
            denom = (p.double() * ap.double()).sum().item()
            if not (denom > 0.0 and math.isfinite(denom)):
                raise RuntimeError("non-positive/invalid damped normal product")
            alpha = rr / denom
            u = u + alpha * p
            r = r - alpha * ap
            rr_new = r.double().square().sum().item()
            p = r + (rr_new / rr) * p
            rr = rr_new
            steps += 1
        ju = forward(u)
        nres = (rhs-u-reverse(ju)).double().norm().item() / max(math.sqrt(rr0), 1e-30)
    with torch.no_grad():
        commit = m.detach() + u.detach()
        after, f_after = source(commit)
        def mse(v):
            return v.double().square().mean().item()
        stats = {"cg_steps":steps, "normal_relative_residual":nres,
                 "recursive_normal_relative_residual":math.sqrt(rr / rr0) if rr0 else 0.,
                 "write_rms":math.sqrt(mse(u)), "rhs_norm":math.sqrt(rr0),
                 "public_mse_before":mse(actual-f), "public_mse_finite_after":mse(actual-f_after),
                 "nonlinearity_rms":math.sqrt(mse(after-g-ju))}
        stats.update({f"{space}_mse_before":mse(e), f"{space}_mse_linear_after":mse(e-ju),
                      f"{space}_mse_finite_after":mse(target-after)})
    sync()
    stats["write_seconds"] = time.perf_counter() - start
    return commit, stats
