"""First archived PushT root only. No fitted or updated weights; no data downloads."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/p1a"))
from prbd_dino_arrival_native_probe import DEFAULT_CHECKPOINT, NativeArrival, OUT


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path.insert(0, str(OUT / "author_source"))
    payload = torch.load(DEFAULT_CHECKPOINT, map_location="cpu")
    predictor = payload["predictor"].eval().cuda().requires_grad_(False)
    for attention, _ in predictor.transformer.layers:
        attention.bias = attention.bias.cuda()  # author's mask is a plain tensor
    act = payload["action_encoder"].eval().cuda().requires_grad_(False)
    del payload
    op = NativeArrival(SimpleNamespace(predictor=predictor, num_hist=3))
    data = torch.load(OUT / "native_tensors.pt", map_location="cpu")
    source = data["source_z"][:1].cuda()
    observed = data["observed"][:1].cuda()
    y = observed[:, 0, 3]
    truth = observed[:, 0, 5] - observed[:, 1, 5]
    zero = data["arms"]["zero"]["forecast"][0, :, 1].cuda()
    archived = zero[0] - zero[1]
    hold = source[:, 0, 0, -10:]
    east = source[:, -1, 0, -10:]
    north_raw = source.new_tensor([0, -.2]).expand(1, 5, 2)
    north = act(((north_raw-source.new_tensor([-.0087,.0068])) /
                 source.new_tensor([.2019,.2002])).reshape(1, 1, 10))[:, 0]
    public = op.append(source, y, east)
    chart = source.new_zeros(1, 16, 1, 64, requires_grad=True)

    def active_issue(window, m):
        return op.issue(window, m.expand(-1, -1, window.shape[1]*196, -1))[0]

    def source_read(m):
        return op.canonical_obs(active_issue(source, m))

    def contrast(m):
        future = []
        for action in (north, hold):
            window = public.clone()
            window[:, -1, :, -10:] = action[:, None]
            pred = active_issue(window, m)
            window = op.append(window, pred[..., :394], action)
            future.append(op.canonical_obs(active_issue(window, m)))
        return future[0] - future[1]

    z = source_read(chart)
    e = (y-z).detach()
    g = torch.autograd.grad((z*e).sum(), chart)[0].detach()
    d = contrast(chart)
    r = (truth-d).detach()
    q = torch.autograd.grad((d*r).sum(), chart)[0].detach()
    unit = g/g.square().mean().sqrt()
    def scalar(x):
        return float(x.detach().double())
    def dot(x, y):
        return (x.double()*y.double()).sum()

    with torch.no_grad():
        eps = .001  # predetermined chart RMS perturbation; numerical check only
        ds = (source_read(eps*unit)-source_read(-eps*unit))/(2*eps)
        dd = (contrast(eps*unit)-contrast(-eps*unit))/(2*eps)
        def report(grad, residual, direction):
            adj, fd = dot(grad, unit), dot(residual, direction)
            return {"adjoint_dot": scalar(adj), "centered_difference_dot": scalar(fd),
                    "relative_discrepancy": scalar((adj-fd).abs()/adj.abs()),
                    "cosine_of_output_direction_and_required_residual":
                    scalar(fd/(direction.double().norm()*residual.double().norm()))}
        parity = scalar((d-archived).abs().max())
        assert parity < .001, parity  # single-root rerun vs archived batch8
        result = {"root_index_zero_based":0,"future_horizon":2,
                  "parameter_updates":0,"chart":"one persistent shift per native head/channel, tied over all visible sources; passed through the existing K and V inputs each imagined step",
                  "units":"sum over archived 196 x 394 public encoded coordinates; not pixels",
                  "finite_difference_chart_rms":eps,
                  "zero_contrast_vs_archived_max_abs":parity,
                  "source_east":report(g, e, ds),
                  "future_north_minus_hold":report(q, r, dd),
                  "cosine_of_source_and_future_state_gradients":scalar(dot(g,q)/(g.double().norm()*q.double().norm()))}
    (HERE / "result.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    main()
