"""Cache frozen RGB latents and executed action blocks from ordinary offline episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from .stage0_pusht import ARCHIVE, SOURCE


ROOT = Path(__file__).resolve().parents[1]
FOURROOM_TRAIN = ROOT / "general_jepa/assets/fourroom_tp35_d1_probing.h5"
PUSHT_PRIOR_DEVELOPMENT = ROOT / "general_jepa/results/stage0/pusht_development_sources.npz"
FIT, DEV, SEED = 64, 16, 0
STRIDE, FRAMES = 5, 17
SPAN = STRIDE * (FRAMES - 1)


def select_windows(ids, lengths):
    """Split source IDs before reading pixels and fix one phase-aligned window per source."""
    eligible = np.asarray(ids)[np.asarray(lengths)[ids] > SPAN]
    if len(eligible) < FIT + DEV:
        raise ValueError(f"Need {FIT + DEV} distinct complete episodes, found {len(eligible)}")
    rng = np.random.default_rng(SEED)
    selected = rng.choice(eligible, size=FIT + DEV, replace=False)
    starts = STRIDE * rng.integers((lengths[selected] - SPAN - 1) // STRIDE + 1)
    return selected, starts


def write_manifest(path, task, source, ids, starts, lengths, **extra):
    metadata = {
        "task": task,
        "source": str(source),
        "selection_seed": SEED,
        "source_ids": ids.tolist(),
        "fit_ids": ids[:FIT].tolist(),
        "dev_ids": ids[FIT:].tolist(),
        "source_raw_lengths": lengths[ids].tolist(),
        "window_starts_raw": starts.tolist(),
        "frames_per_window": FRAMES,
        "raw_steps_per_block": STRIDE,
        **extra,
    }
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")


def extract_pusht(output):
    """Decode the stipulated tar in the base Python environment with imagecodecs."""
    if output.exists():
        raise FileExistsError(output)
    sys.path.insert(0, str(SOURCE))
    from read_official_pusht_history import read_rows

    with np.load(PUSHT_PRIOR_DEVELOPMENT, allow_pickle=False) as prior:
        prior_development = set(prior["source_ids"].tolist())
    with tarfile.open(ARCHIVE, "r:") as archive:
        index = {member.name: member for member in archive.getmembers()}
        field = "meta/episode_ends"
        metadata = json.load(archive.extractfile(index[f"shard_00.zarr/{field}/.zarray"]))
        ends, _ = read_rows(archive, index, field, np.arange(metadata["shape"][0]))
        offsets = np.r_[0, ends[:-1]]
        lengths = ends - offsets
        seeds, _ = read_rows(archive, index, "data/reset_seed", offsets)
        if len(np.unique(seeds)) != len(seeds):
            raise ValueError("Training archive includes repeated reset seeds")
        available = np.asarray([i for i in range(len(offsets)) if i not in prior_development])
        ids, starts = select_windows(available, lengths)
        rows = offsets[ids] + starts
        rgb, _ = read_rows(archive, index, "data/img", (rows[:, None] + np.arange(0, SPAN + 1, STRIDE)).ravel())
        outgoing = (rows[:, None] + np.arange(SPAN)).ravel()
        absolute, _ = read_rows(archive, index, "data/action", outgoing)
        # Position of the cursor is used solely to express the logged absolute
        # control in the published relative PushT action coordinates.
        cursor = read_rows(archive, index, "data/state", outgoing)[0][:, :2]
        relative = (absolute - cursor) / np.float32(100)
        np.testing.assert_allclose(cursor + np.float32(100) * relative, absolute, atol=3.1e-5, rtol=0)
    if not np.isfinite(relative).all():
        raise ValueError("Nonfinite converted PushT control")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(
        output.with_suffix(".json"), "pusht", ARCHIVE, ids, starts, lengths,
        reset_seeds=seeds[ids].tolist(),
        prior_development_ids_excluded=sorted(prior_development),
        action_units="(logged absolute target - logged cursor) / 100, no saturation of logged control",
        relative_components_outside_unit_bounds=int((np.abs(relative) > 1).sum()),
    )
    with output.open("xb") as stream:
        np.savez_compressed(stream, source_ids=ids,
                            rgb=rgb.reshape(FIT + DEV, FRAMES, *rgb.shape[1:]),
                            raw_actions=relative.reshape(FIT + DEV, FRAMES - 1, STRIDE, 2))
    print(f"Extracted {FIT} PushT fit and {DEV} internal-dev episodes into {output}", flush=True)


def fourroom_windows(source, ids, starts):
    """Read only the needed phase-aligned RGB and executed controls from HDF5."""
    lengths = np.asarray(source["ep_len"], dtype=np.int64).reshape(-1)
    offsets = np.asarray(source["ep_offset"], dtype=np.int64).reshape(-1)
    if len(lengths) != 600 or not np.array_equal(offsets, np.r_[0, np.cumsum(lengths[:-1])]):
        raise ValueError("Expected the previously audited 600-episode FourRoom probing train release")
    for episode, local in zip(ids, starts, strict=True):
        start = int(offsets[episode] + local)
        stop = start + SPAN
        timeline = np.asarray(source["step_idx"][start:stop + 1]).reshape(-1)
        if not np.array_equal(timeline - timeline[0], np.arange(SPAN + 1)):
            raise ValueError("FourRoom window crosses a discontinuity")
        yield source["pixels"][start:stop + 1:STRIDE], source["action"][start:stop].reshape(
            FRAMES - 1, STRIDE, 2)


def encode(task, source_path, output, device):
    """Use the corresponding frozen host. The training packet has no RGB or reward labels."""
    import torch
    from .lewm_rollout import _native_module

    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    host = _native_module("gile_lewm").make_host(task, device)
    if host.frameskip != STRIDE or any(p.requires_grad for p in host.parameters()):
        raise ValueError("The training cache requires the frozen five-control host")

    def collect(rows):
        latents, actions = [], []
        with torch.no_grad():
            for rgb, raw in rows:
                if (rgb.shape != (FRAMES, 224, 224, 3) or rgb.dtype != np.uint8
                        or raw.shape != (FRAMES - 1, STRIDE, 2) or not np.isfinite(raw).all()):
                    raise ValueError("Expected complete native 224x224 RGB and raw command blocks")
                latents.append(host.encode_rgb(rgb).cpu().float())
                actions.append(host.pack_actions(raw).cpu().float())
        return torch.stack(latents), torch.stack(actions)

    output.parent.mkdir(parents=True, exist_ok=True)
    if task == "pusht":
        manifest = json.loads(source_path.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(source_path, allow_pickle=False) as raw:
            ids = raw["source_ids"].copy()
            latents, actions = collect(zip(raw["rgb"], raw["raw_actions"], strict=True))
    else:
        import h5py
        import hdf5plugin  # Registers the release's compressed HDF5 filters.

        if source_path.name != FOURROOM_TRAIN.name:
            raise ValueError("Use the designated official probing train HDF5, not an evaluation task pack")
        with h5py.File(source_path, "r") as source:
            lengths = np.asarray(source["ep_len"], dtype=np.int64).reshape(-1)
            # Probe-validation duplicates the first 150 training episodes. The
            # published 50-task evaluation pack is a separate asset.
            ids, starts = select_windows(np.arange(150, len(lengths)), lengths)
            latents, actions = collect(fourroom_windows(source, ids, starts))
        metadata = output.with_suffix(".json")
        write_manifest(metadata, task, source_path, ids, starts, lengths,
                       reserved_duplicate_probing_val_prefix=[0, 149],
                       action_units="logged raw two-coordinate control")
        manifest = json.loads(metadata.read_text(encoding="utf-8"))
    if (latents.shape != (FIT + DEV, FRAMES, host.latent_dim)
            or actions.shape != (FIT + DEV, FRAMES - 1, host.action_dim)
            or not torch.isfinite(latents).all() or not torch.isfinite(actions).all()
            or ids.tolist() != manifest["source_ids"]):
        raise ValueError("Invalid frozen training cache or source-ID alignment")
    with output.open("xb") as stream:
        torch.save({"latents": latents, "actions": actions, "source_ids": torch.from_numpy(ids),
                    "fit_count": FIT, "dev_count": DEV, "manifest": manifest}, stream)
    print(f"Cached {task} latents {tuple(latents.shape)}, actions {tuple(actions.shape)} to {output}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    extraction = phases.add_parser("extract-pusht")
    extraction.add_argument("--out", type=Path, required=True)
    encoding = phases.add_parser("encode")
    encoding.add_argument("--task", choices=("pusht", "fourroom"), required=True)
    encoding.add_argument("--source", type=Path, required=True)
    encoding.add_argument("--out", type=Path, required=True)
    encoding.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.phase == "extract-pusht":
        extract_pusht(args.out)
    else:
        encode(args.task, args.source, args.out, args.device)


if __name__ == "__main__":
    main()
