"""Get one chronological public train history; selection never reads outcomes.

Uses official training shard 00 only. No checkpoint, model, simulator, contact
filter, validation data, or digest is used. Run with base Anaconda Python.
"""
import json
import os
from pathlib import Path
import re
import tarfile
import time

import imagecodecs
import numpy as np
import requests


HERE = Path(__file__).resolve().parent
URL = "https://huggingface.co/datasets/physical-world/physical-world-dataset-release/resolve/main/tar/pusht/rollouts/shard_00.tar"
MANIFEST_URL = "https://huggingface.co/datasets/physical-world/physical-world-dataset-release/raw/main/pusht/fresh_iid/manifest.json"
ARCHIVE = HERE / "official_pusht_train_shard_00.tar"
REPORT = HERE / "official_pusht_history.json"
PACK = HERE / "official_pusht_history.npz"
TOTAL_BYTES = 340889600
JOB = HERE / "official_pusht_history_job.json"


def job_status(status, **fields):
    record = {"pid": os.getpid(), "status": status, "time_unix": time.time(),
              "part_path": str(ARCHIVE.with_suffix(".tar.part")), "archive_path": str(ARCHIVE),
              **fields}
    JOB.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


def download():
    if ARCHIVE.exists():
        if ARCHIVE.stat().st_size != TOTAL_BYTES:
            raise RuntimeError("Existing archive has the wrong byte length")
        return {"status": "existing_full_archive", "bytes": TOTAL_BYTES}
    partial = ARCHIVE.with_suffix(".tar.part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > TOTAL_BYTES:
        raise RuntimeError("Partial file exceeds the expected complete archive")
    if offset == TOTAL_BYTES:
        partial.rename(ARCHIVE)
        return {"status": "complete_partial_promoted", "bytes": offset}
    started, written, progress = time.monotonic(), offset, offset
    print("pid", os.getpid(), "resume_offset", offset, "part", str(partial), flush=True)
    job_status("downloading", downloaded_bytes=offset, total_bytes=TOTAL_BYTES)
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(URL + "?download=true", headers=headers, stream=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        if response.status_code == 206:
            bounds = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not bounds or tuple(map(int, bounds.groups())) != (offset, TOTAL_BYTES - 1, TOTAL_BYTES):
                raise RuntimeError(f"Wrong resume Content-Range: {response.headers.get('Content-Range')}")
        elif response.status_code != 200 or offset:
            raise RuntimeError(f"Cannot append status {response.status_code} at offset {offset}")
        if "Content-Length" in response.headers and int(response.headers["Content-Length"]) != TOTAL_BYTES - offset:
            raise RuntimeError("Response length differs from the exact remaining byte range")
        print("http", response.status_code, "content_range", response.headers.get("Content-Range"), flush=True)
        with partial.open("ab" if offset else "xb") as stream:
            if stream.tell() != offset:
                raise RuntimeError("Partial file changed before exclusive append")
            for data in response.iter_content(262144):
                if not data:
                    continue
                stream.write(data)
                written += len(data)
                elapsed = time.monotonic() - started
                if written - progress >= 4 * 1024 ** 2:
                    print("download", written, "bytes", round(elapsed, 1), "seconds", flush=True)
                    stream.flush()
                    job_status("downloading", downloaded_bytes=written, total_bytes=TOTAL_BYTES,
                               resume_offset=offset, elapsed_seconds=elapsed,
                               stream_bytes_per_second=(written - offset) / elapsed)
                    progress = written
    if written != TOTAL_BYTES:
        raise RuntimeError(f"Wrong whole-file length: {written}")
    partial.rename(ARCHIVE)
    return {"status": "downloaded_complete", "bytes": written,
            "resume_offset": offset, "seconds": time.monotonic() - started}


def read_rows(archive, index, field, rows):
    prefix = f"shard_00.zarr/{field}/"
    metadata = json.load(archive.extractfile(index[prefix + ".zarray"]))
    output = np.empty((len(rows), *metadata["shape"][1:]), dtype=metadata["dtype"])
    first_chunk = metadata["chunks"][0]
    for chunk_id in np.unique(rows // first_chunk):
        suffix = ".".join([str(int(chunk_id)), *("0" for _ in metadata["chunks"][1:])])
        compressed = archive.extractfile(index[prefix + suffix]).read()
        raw = imagecodecs.blosc_decode(compressed) if metadata["compressor"] else compressed
        chunk = np.frombuffer(raw, dtype=metadata["dtype"]).reshape(metadata["chunks"])
        take = rows // first_chunk == chunk_id
        output[take] = chunk[rows[take] % first_chunk]
    return output, metadata


def main():
    report = {"source": URL, "split": "training shard_00 only",
              "selection_rule": "earliest global row t strictly after 1078 with same-episode [t-10,t+20]",
              "selection_inputs": ["frozen global row 1078", "episode boundaries"],
              "used_models": False, "used_contact_or_motion_selection": False}
    try:
        report["download"] = download()
        job_status("extracting_public_history", downloaded_bytes=TOTAL_BYTES)
        with tarfile.open(ARCHIVE, "r:") as archive:
            index = {member.name: member for member in archive.getmembers()}
            end_meta = json.load(archive.extractfile(index["shard_00.zarr/meta/episode_ends/.zarray"]))
            end_payload = archive.extractfile(index["shard_00.zarr/meta/episode_ends/0"]).read()
            ends = np.frombuffer(end_payload, dtype=end_meta["dtype"])[:end_meta["shape"][0]]
            begin = 0
            for episode, stop in enumerate(ends):
                stop = int(stop)
                center = max(1079, begin + 10)
                if center + 20 < stop:
                    break
                begin = stop
            else:
                raise RuntimeError("No eligible same-episode history after fixed row")
            if center - 15 < begin:
                raise RuntimeError("The frozen center has no same-episode source window at t-15")
            frames = np.arange(center - 15, center + 21, dtype=np.int64)
            action_rows = frames[:-1]
            rgb, rgb_meta = read_rows(archive, index, "data/img", frames)
            raw_state, state_meta = read_rows(archive, index, "data/state", frames)
            absolute, action_meta = read_rows(archive, index, "data/action", action_rows)
        # Only visible pusher position enters the pack; published proprio uses zero velocity.
        public = np.concatenate((raw_state[:, :2], np.zeros((len(frames), 2), dtype=np.float32)), axis=1).astype(np.float32)
        del raw_state
        response = requests.get(MANIFEST_URL, timeout=20)
        response.raise_for_status()
        manifest_cache = HERE / "public_assets" / "pusht_manifest.json"
        manifest_cache.parent.mkdir(parents=True, exist_ok=True)
        manifest_cache.write_text(response.text, encoding="utf8")
        action_stats = response.json()["action_stats_px"]["absolute"]
        action_mean = np.asarray(action_stats["mean"], dtype=np.float32)
        action_std = np.asarray(action_stats["std"], dtype=np.float32)
        proprio_mean = np.asarray([236.6155, 264.5674, -2.93032027, 2.54307914], dtype=np.float32)
        proprio_std = np.asarray([101.1202, 87.0112, 74.84556075, 74.14009094], dtype=np.float32)
        normalized_actions = (absolute.astype(np.float32) - action_mean) / action_std
        np.savez_compressed(PACK, rgb=rgb, public_proprio_raw=public,
                            public_proprio_normalized=(public - proprio_mean) / proprio_std,
                            executed_absolute_actions=absolute,
                            executed_absolute_actions_normalized=normalized_actions,
                            executed_action_global_rows=action_rows,
                            rgb_global_rows=frames, rgb_episode_raw_steps=frames - begin,
                            issued_source_context_indices=np.asarray([0, 5, 10]),
                            actual_arrival_index=np.asarray(15),
                            current_context_indices=np.asarray([5, 10, 15]),
                            future_target_indices=np.asarray([20, 25, 30, 35]),
                            issued_source_action_block_normalized=normalized_actions[10:15].reshape(1, 10),
                            future_action_blocks_normalized=normalized_actions[15:35].reshape(4, 10))
        report.update(status="complete_public_history", package=str(PACK),
                      episode_id_in_shard=episode, episode_global_half_open=[begin, stop],
                      center_global_row=center, center_episode_raw_step=center - begin,
                      rgb_global_inclusive=[int(frames[0]), int(frames[-1])],
                      rgb_shape=list(rgb.shape), executed_action_shape=list(absolute.shape),
                      includes_previously_fixed_row_1078=bool(frames[0] <= 1078 <= frames[-1]),
                      action_unit="absolute pixel cursor target, before checkpoint normalization",
                      normalization={"manifest_source": MANIFEST_URL, "manifest_cache": str(manifest_cache),
                                     "action_absolute": action_stats,
                                     "proprio_mean": proprio_mean.tolist(), "proprio_std": proprio_std.tolist(),
                                     "proprio_velocity": "zero-filled as in official released PushT observation reader"},
                      horizon_alignment={"history_global_rows": [center - 10, center - 5, center],
                                         "issued_source_history_global_rows": [center - 15, center - 10, center - 5],
                                         "issued_source_commands_half_open": [center - 5, center],
                                         "actual_arrival_global_row": center,
                                         "H1": {"commands_half_open": [center, center + 5], "target": center + 5},
                                         "H4": {"commands_half_open": [center, center + 20], "target": center + 20}},
                      terminal_alignment={"last_rgb_global_row": center + 20,
                                          "outgoing_action_from_last_rgb_included": False,
                                          "consequence_after_last_rgb_included": False,
                                          "meaning": "last RGB is a real arrived consequence; no subsequent outcome is claimed"},
                      released_array_metadata={"rgb": rgb_meta, "state_source": state_meta, "action": action_meta},
                      public_input_fields=["rgb", "pusher_xy", "zero_filled_velocity", "executed_absolute_actions"],
                      excluded_model_inputs=["block_pose", "CoM", "n_contacts", "future_observations_before_arrival"])
        print(json.dumps({key: report[key] for key in ("status", "episode_global_half_open", "center_global_row", "rgb_shape")}), flush=True)
    except Exception as error:
        report.update(status="incomplete_no_trajectory_claim", error_type=type(error).__name__, error=str(error))
        partial = ARCHIVE.with_suffix(".tar.part")
        report["partial_archive_bytes"] = partial.stat().st_size if partial.exists() else 0
        print(json.dumps(report), flush=True)
        raise
    finally:
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        job_status(report.get("status", "stopped"), report=str(REPORT), package=str(PACK),
                   partial_archive_bytes=report.get("partial_archive_bytes"))


if __name__ == "__main__":
    import msvcrt

    lock_path = HERE / "official_pusht_history.lock"
    with lock_path.open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"1")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            main()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
