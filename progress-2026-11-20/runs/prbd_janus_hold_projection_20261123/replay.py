"""Per-history-output null projection; no training or use of future labels in projection."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FINITE = HERE.parent / "prbd_janus_finite_write_20261123"
sys.path.insert(0, str(ROOT / "research/p1a"))
sys.path.insert(0, str(FINITE))
from prbd_dino_arrival_native_probe import NativeArrival, DEFAULT_CHECKPOINT, OUT
from native_write import issue


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--archive", type=Path, default=OUT)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(args.archive / "author_source"))
    payload = torch.load(args.checkpoint, map_location="cpu")
    pred = payload["predictor"].to(args.device).eval().requires_grad_(False)
    for attn, _ in pred.transformer.layers:
        attn.bias = attn.bias.to(args.device)
    act = payload["action_encoder"].to(args.device).eval().requires_grad_(False)
    del payload
    op = NativeArrival(SimpleNamespace(predictor=pred, num_hist=3))
    inputs = torch.load(args.archive / "native_tensors.pt", map_location="cpu")
    states = torch.load(FINITE / "states.pt", map_location="cpu")
    assert states["root_indices"] == list(range(8))
    rows = []
    for i, proposed in enumerate(states["state"]):
        w = inputs["source_z"][i:i+1].to(args.device)
        y = inputs["observed"][i:i+1, 0, 3].to(args.device)
        u = proposed[None].to(w)
        zero = torch.zeros_like(u).requires_grad_(True)
        def protected(m):
            return torch.cat([issue(op, w[:, :t], m)[0, 0, 384:394] for t in (1, 2)])
        h = protected(zero)
        J = torch.stack([torch.autograd.grad(z, zero, retain_graph=True)[0].flatten()
                         for z in h]).detach().double()
        with torch.no_grad():
            _, s, vh = torch.linalg.svd(J, full_matrices=False)
            basis = vh[s > s[0] * max(J.shape) * torch.finfo(w.dtype).eps]
            v = u.flatten().double()
            vproj = v - basis.T @ (basis @ v)
            up = vproj.reshape_as(u).to(u)
            obs_hold = w[0, 1:, 0, 384:394].flatten()
            north = w.new_tensor([0., -.2]).expand(1, 5, 2)
            north = act(((north-w.new_tensor([-.0087,.0068])) /
                         w.new_tensor([.2019,.2002])).reshape(1,1,10))[:,0]
            hold = w[:,0,0,-10:]
            result = {}
            true = inputs["observed"][i,:,4:].double()
            for label, m in (("omit", zero), ("finite", u), ("protect", up)):
                ph = protected(m).detach()
                fut = []
                for cmd in (north, hold):
                    win = op.append(w, y, cmd)
                    seq = []
                    for _ in range(4):
                        z = issue(op, win, m)
                        seq.append(op.canonical_obs(z)[0].cpu().double())
                        win = op.append(win, z[..., :394], cmd)
                    fut.append(torch.stack(seq))
                fut = torch.stack(fut)
                delta = fut[0] - fut[1] - (true[0] - true[1])
                result[label] = dict(
                    protected_first_order_rms=(J @ m.flatten().double()).square().mean().sqrt().item(),
                    protected_finite_rms=(ph - h).double().square().mean().sqrt().item(),
                    protected_endpoint_mse=(ph - obs_hold).double().square().mean().item(),
                    source_public_mse=(op.canonical_obs(issue(op,w,m))-y).double().square().mean().item(),
                    contrast_sse=delta.square().sum((-1,-2)).tolist(),
                    endpoint_mse=(fut-true).square().mean((0,2,3)).tolist())
            rows.append(dict(root=i, rank=len(basis), removed_norm_fraction=((v-vproj).norm()/v.norm()).item(),
                             singular_values=s.tolist(), arms=result))
            print("scored root", i, flush=True)
    metrics = {}
    for arm in ("omit","finite","protect"):
        metrics[arm] = {}
        for k in rows[0]["arms"][arm]:
            v = torch.tensor([r["arms"][arm][k] for r in rows], dtype=torch.float64)
            metrics[arm][k] = (v.sum(0) if k=="contrast_sse" else v.mean(0)).tolist()
    original = json.loads((FINITE / "results.json").read_text())
    for arm in ("omit","finite"):
        a, b = (torch.tensor(t["contrast_sse"],dtype=torch.float64) for t in (metrics[arm],original["summary"][arm]))
        torch.testing.assert_close(a,b,rtol=1e-4,atol=.01)
    (HERE / "scores.json").write_text(json.dumps(dict(device=args.device,roots=rows,aggregate=metrics),
                                                 indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
