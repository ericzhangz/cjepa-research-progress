"""Run a FourRoom-trained dual-clock checkpoint on matched real activities.

The checkpoint must carry its task, clock mechanism, and trainable parameters.
Candidates come from a separately loaded, frozen released FourRoom model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.fourroom_full_activity import collect_episode
from general_jepa.stateful_jepa import DualClockJEPA
from general_jepa.train_fourroom_full_activity import copy_parameters, serial_tensors
from general_jepa.train_standard_ant_activity import load_training_host, write_json


ROOT = Path(__file__).resolve().parent
SETUPS = ROOT / "results/fourroom_first_update_audit_20261210/setups"
SOURCES = (25, 30)


def load_checkpoint(path, device):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(packet, dict) or packet.get("task") != "fourroom":
        raise ValueError("Checkpoint must explicitly identify FourRoom training data")
    mechanism = packet.get("mechanism")
    if mechanism not in {"dual", "event"} or not isinstance(packet.get("parameters"), dict):
        raise ValueError("Checkpoint must include dual/event mechanism and named trainable parameters")
    host = load_training_host("fourroom", device)
    model = DualClockJEPA(host, visual_dim=192, memory_tokens=2, lora_rank=packet.get("lora_rank", 4),
                          mechanism=mechanism, mix_scope=packet.get("mix_scope", "static"))
    copy_parameters(model, packet["parameters"])
    return model.eval(), mechanism


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--selection", choices=("sample", "hard"), default="sample")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    device = torch.device("cuda", torch.cuda.current_device()) if args.device == "cuda" else torch.device("cpu")
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.75, device)
    model, mechanism = load_checkpoint(args.checkpoint, device)
    frozen = load_training_host("fourroom", device).eval().requires_grad_(False)
    args.output.mkdir(parents=True, exist_ok=True)
    traces = []
    with sdpa_kernel(SDPBackend.MATH):
        for source in SOURCES:
            setup = torch.load(SETUPS / f"source{source:02d}.pt", map_location="cpu", weights_only=True)
            destination = args.output / f"source{source:02d}.pt"
            if destination.exists():
                raise FileExistsError(f"Refusing to overwrite an existing episode: {destination}")
            # The same source-specific generator stream is used for all paired arms.
            seed = 140000 + 16 * source
            start = time.perf_counter()
            episode = collect_episode(model, frozen, None, source, 0, seed, timing="early",
                                      setup_snapshot=setup, selection=args.selection, collect_probes=False)
            episode = serial_tensors(episode)
            episode.pop("setup_snapshot", None)
            torch.save(dict(source=source, sampling_seed=seed, episode=episode), destination)
            traces.append(dict(source=source, success=bool(episode["success"]),
                               first_hit_raw=episode["first_hit_raw"], raw_steps=episode["raw_steps"],
                               decisions=len(episode["decisions"]), seconds=time.perf_counter() - start,
                               trace=str(destination)))
            write_json(args.output / "RESULTS.json", dict(task="fourroom", mechanism=mechanism,
                       checkpoint=str(args.checkpoint), selection=args.selection,
                       planner="frozen released FourRoom 200 samples, max 90 iterations",
                       deadline_raw=210, matched_sources=list(SOURCES), rows=traces))
            print(json.dumps(traces[-1], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
