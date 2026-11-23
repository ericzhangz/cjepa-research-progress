"""Read-only audit of the finite, saved DINO north-minus-stop output correction."""
import json
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "prbd_dino_arrival_native_probe"


def main():
    raw = torch.load(SOURCE / "native_tensors.pt", map_location="cpu", weights_only=True)
    reference = json.loads((SOURCE / "results.json").read_text(encoding="utf-8"))
    truth = raw["observed"][:, :, 4:].double()
    zero = raw["arms"]["zero"]["forecast"].double()
    full = raw["arms"]["full"]["forecast"].double()
    assert truth.shape == zero.shape == full.shape == (8, 2, 4, 196, 394)
    contrast = lambda x: x[:, 0] - x[:, 1]
    required = contrast(truth) - contrast(zero)
    issued = contrast(full) - contrast(zero)
    rr = required.square().sum((-1, -2))
    dd = issued.square().sum((-1, -2))
    dot = (issued * required).sum((-1, -2))
    assert (dd > 0).all() and (rr > 0).all()
    gain = 2 * dot - dd
    for arm, score in (("zero", rr), ("full", rr - gain)):
        stored = reference["arms"][arm]["contrast_error_sse_per_episode"]
        torch.testing.assert_close(score, torch.tensor(stored, dtype=score.dtype))

    per_root = []
    for i in range(len(rr)):
        for h in range(rr.shape[1]):
            per_root.append(dict(root_archive_index=i, H=h+1, required_sse=rr[i,h].item(),
                                 dot=dot[i,h].item(), correction_sse=dd[i,h].item(),
                                 cosine=(dot[i,h] / (rr[i,h] * dd[i,h]).sqrt()).item(),
                                 sse_gain_at_archived_amplitude=gain[i,h].item()))
    summary = []
    for h in range(rr.shape[1]):
        r, d, q = rr[:,h], dd[:,h], dot[:,h]
        summary.append(dict(H=h+1, positive_dots=int((q>0).sum()), actual_improvements=int((gain[:,h]>0).sum()),
                            total_sse_without_write=float(r.sum()), total_gain_archived=float(gain[:,h].sum()),
                            cosine_pooled=float(q.sum()/(r.sum()*d.sum()).sqrt()),
                            max_fraction_common_nonnegative=float(q.sum().clamp_min(0).square()/(d.sum()*r.sum())),
                            max_fraction_per_root_nonnegative=float((q.clamp_min(0).square()/d).sum()/r.sum()),
                            max_fraction_per_root_signed=float((q.square()/d).sum()/r.sum())))
    out = {"source": "../prbd_dino_arrival_native_probe/native_tensors.pt",
           "unit": "archived zero-based root index; H in action blocks; SSE in 196x394 host observation coordinates",
           "summary": summary, "per_root": per_root}
    (HERE / "scores.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
