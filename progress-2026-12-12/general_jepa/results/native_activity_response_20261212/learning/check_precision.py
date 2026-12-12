"""Check archived observations, frozen actions, and the native convolution precision boundary."""
from collections import defaultdict
import json

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.evaluate_dual_clock_fourroom import SETUPS
from general_jepa.fourroom_full_activity import _encode
from general_jepa.train_dual_clock_fourroom_offline import OUT
from general_jepa.train_native_activity import STUDY, batch_data, setup
from general_jepa.train_standard_ant_activity import load_training_host, write_json


def inputs(eps):
    by_time = defaultdict(list)
    for ep in eps:
        for d in ep["decisions"]:
            by_time[d["raw_start"]].append(d["candidates"])
    for plans in by_time.values():
        for step in torch.stack(plans).flatten(0,1).unbind(1):
            yield step
    for t in range(max(len(ep["blocks"]) for ep in eps)):
        acts = [ep["blocks"][t]["action"] for ep in eps if t < len(ep["blocks"])
                and ep["blocks"][t]["observed"] is not None]
        if acts:
            yield torch.stack(acts)


@torch.no_grad()
def main():
    device = setup()
    host = load_training_host("fourroom", device).eval().requires_grad_(False)
    check = []
    with sdpa_kernel(SDPBackend.MATH):
        for src in (25,30):
            name = f"source{src:02d}.pt"
            root = torch.load(SETUPS/name, map_location="cpu", weights_only=True)
            old = torch.load(OUT/"fourroom_closed_loop"/"dual_task"/name, map_location="cpu", weights_only=True)["episode"]
            for tf in (False,True):
                torch.backends.cudnn.allow_tf32 = tf
                delta = {}
                for frame, z in (("pixels","initial_anchor"), ("goal_pixels","goal")):
                    now = _encode(host, root[frame].numpy()[None])[0]
                    delta[z] = (now-old[z]).abs().max().item()
                check.append(dict(source=src, cudnn_tf32=tf, max_abs=delta))
                if tf:
                    assert max(delta.values()) == 0
        errors, counts = [], defaultdict(int)
        for _, eps in batch_data():
            for actions in inputs(eps):
                packed = actions.contiguous()[:, None].to(device)
                torch.backends.cudnn.allow_tf32 = False
                fit = host.action_embedding(packed)
                torch.backends.cudnn.allow_tf32 = True
                deploy = host.action_embedding(packed)
                errors.append((fit-deploy).abs().max())
                counts[len(packed)] += 1
        result = dict(anchor_checks=check, action_call_counts=counts,
                      max_abs_action_embedding=float(torch.stack(errors).max()))
    print(json.dumps(result))
    write_json(STUDY/"PRECISION.json", result)


if __name__ == "__main__":
    main()
