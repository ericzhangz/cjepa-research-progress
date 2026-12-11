"""Paired, untrained hidden interventions during FourRoom normal activities."""

from __future__ import annotations

import json
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.fourroom_full_activity import _encode, collect_episode
from general_jepa.stateful_jepa import DualClockJEPA
from general_jepa.train_fourroom_full_activity import serial_tensors
from general_jepa.train_standard_ant_activity import load_training_host, write_json


ROOT = Path(__file__).resolve().parent
SETUPS = ROOT / "results/fourroom_first_update_audit_20261210/setups"
OUTPUT = ROOT / "results/dual_clock_activity_20261211/paired_untrained"
SOURCES = (25, 30)
INIT_SEED = 1024
INTERVENTION_RAW = 5
COORDINATE_SCALE = .05


def main():
    torch.set_num_threads(2)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(.75, device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(INIT_SEED)
    model = DualClockJEPA(load_training_host("fourroom", device), visual_dim=192).eval()
    frozen = load_training_host("fourroom", device).eval().requires_grad_(False)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(task="fourroom", weight_status="untrained published backbone, zero LoRA, random roles",
                    initialization_seed=INIT_SEED, sources=SOURCES, intervention_raw=INTERVENTION_RAW,
                    perturbation="plus/minus a seeded unit direction, per-coordinate RMS 5% of initial hidden RMS",
                    original_planning="released frozen generator, 200 samples, max 90 iterations",
                    activity="sample actual mixture, original 210-step deadline, real first-hit success",
                    planner_seed="42 + source", sampling_seed="140000 + 16 * source",
                    direction_seed="260000 + source")
    write_json(OUTPUT / "PROTOCOL.json", protocol)
    rows = []
    with sdpa_kernel(SDPBackend.MATH), torch.no_grad():
        for source in SOURCES:
            setup = torch.load(SETUPS / f"source{source:02d}.pt", map_location="cpu", weights_only=True)
            initial = _encode(frozen, setup["pixels"].numpy()[None]).to(device)
            goal = _encode(frozen, setup["goal_pixels"].numpy()[None]).to(device)
            hidden = model.initial(initial, goal).hidden
            rms = float(hidden.square().mean().sqrt())
            generator = torch.Generator(device="cpu").manual_seed(260000 + source)
            direction = torch.randn(hidden.shape, generator=generator)
            direction = direction / direction.norm()
            sigma = COORDINATE_SCALE * rms * hidden.numel() ** .5
            for sign in (1., -1.):
                label = "plus" if sign > 0 else "minus"
                destination = OUTPUT / f"source{source:02d}_{label}.pt"
                if destination.exists():
                    raise FileExistsError(f"Refusing to overwrite {destination}")
                started = time.perf_counter()
                episode = collect_episode(model, frozen, None, source, 0, 140000 + 16 * source,
                                          timing="early", setup_snapshot=setup, selection="sample",
                                          collect_probes=False, initial_hidden_delta=sign * sigma * direction,
                                          intervention_raw=INTERVENTION_RAW)
                episode = serial_tensors(episode)
                episode.pop("setup_snapshot", None)
                torch.save(dict(source=source, sign=sign, sigma=sigma, direction=direction,
                                initial_hidden_rms=rms, episode=episode), destination)
                rows.append(dict(source=source, sign=int(sign), sigma=sigma, initial_hidden_rms=rms,
                                 success=bool(episode["success"]), first_hit_raw=episode["first_hit_raw"],
                                 raw_steps=episode["raw_steps"], decisions=len(episode["decisions"]),
                                 seconds=time.perf_counter() - started, trace=str(destination)))
                write_json(OUTPUT / "RESULTS.json", dict(protocol=protocol, rows=rows))
                print(json.dumps(rows[-1]), flush=True)
            plus = torch.load(OUTPUT / f"source{source:02d}_plus.pt", map_location="cpu", weights_only=True)["episode"]
            minus = torch.load(OUTPUT / f"source{source:02d}_minus.pt", map_location="cpu", weights_only=True)["episode"]
            for field in ("action", "actual_controls", "observed"):
                if not torch.equal(plus["blocks"][0][field], minus["blocks"][0][field]):
                    raise AssertionError(f"Pre-intervention physical prefix differed in {field}")
            rows[-1]["raw5_shared_factual_prefix"] = True
            write_json(OUTPUT / "RESULTS.json", dict(protocol=protocol, rows=rows))


if __name__ == "__main__":
    main()
