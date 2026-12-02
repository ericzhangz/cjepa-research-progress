"""Fixed Ant training episodes through bounded read-only HTTP/HDF5 ranges.

No Torch import, model, environment or evaluation-task access. The sibling
protocol.json fixes every source episode, row, split and network limit.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import io
import http.client
import json
from pathlib import Path
import re
import sys
import time
import traceback
import urllib.error
import urllib.request

import h5py
import hdf5plugin  # Registers the original dataset's compression filters.
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
BLOCK = 64*1024


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


class RangeFile(io.RawIOBase):
    def __init__(self, protocol):
        super().__init__()
        self.url = protocol["source_url"]
        self.limit = protocol["network_payload_limit_bytes"]
        self.position = 0
        self.size = None
        self.transport_url = None
        self.cache = OrderedDict()
        self.directory = HERE/"range_cache"
        self.directory.mkdir(exist_ok=True)
        self.ledger_path = HERE/"network.json"
        self.ledger = json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else dict(
            payload_bytes=0, requests=0, limit_bytes=self.limit, ranges=[],
            note="HTTP response payload only; request/response headers and TLS overhead excluded")
        self.last_progress = time.monotonic()

    def download(self, url, expected=None):
        headers = {"User-Agent": "cjepa-fixed-ant-data/1.0", "Accept-Encoding": "identity"}
        if expected is not None:
            start, end = expected
            headers["Range"] = f"bytes={start}-{end-1}"
            if self.ledger["payload_bytes"]+end-start > self.limit:
                raise RuntimeError("Locked256MiB HTTP payload cap would be exceeded")
        for attempt in range(3):
            self.ledger["requests"] += 1
            row = dict(start=None if expected is None else expected[0],
                       end_exclusive=None if expected is None else expected[1], received_bytes=0)
            self.ledger["ranges"].append(row)
            try:
                request_url = self.transport_url if expected is not None and self.transport_url else url
                with urllib.request.urlopen(urllib.request.Request(request_url, headers=headers), timeout=30) as response:
                    row["status"] = response.status
                    if expected is not None:
                        wanted = f"bytes {start}-{end-1}/{self.size}"
                        row["content_range"] = response.headers.get("Content-Range")
                        if response.status != 206 or row["content_range"] != wanted:
                            raise ValueError("Server did not honor exact range: "+str(row["content_range"]))
                        self.transport_url = response.geturl()
                    pieces = []
                    while True:
                        allowance = self.limit-self.ledger["payload_bytes"]
                        if allowance <= 0:
                            raise RuntimeError("Locked256MiB HTTP payload cap reached")
                        piece = response.read(min(64*1024, allowance))
                        if not piece:
                            break
                        pieces.append(piece)
                        self.ledger["payload_bytes"] += len(piece)
                        row["received_bytes"] += len(piece)
                    data = b"".join(pieces)
                    if expected is not None and len(data) != end-start:
                        raise ValueError("Incomplete exact HTTP range")
                    return data
            except (urllib.error.URLError, OSError, http.client.IncompleteRead) as error:
                row["error"] = type(error).__name__+": "+str(error)
                if attempt == 2:
                    raise
                time.sleep(attempt+1)
            finally:
                write_json(self.ledger_path, self.ledger)
                if time.monotonic()-self.last_progress > 8:
                    print(json.dumps(dict(phase="range_read", payload_bytes=self.ledger["payload_bytes"],
                        requests=self.ledger["requests"])), flush=True)
                    self.last_progress = time.monotonic()

    def metadata(self, protocol):
        path = HERE/"source_metadata.json"
        if path.exists():
            record = json.loads(path.read_text())
        else:
            api = "https://huggingface.co/api/datasets/jepa-world-models/h-jepa/tree/main?recursive=false&expand=false"
            entries = json.loads(self.download(api))
            candidates = [entry for entry in entries if entry["path"].startswith("visual_antmaze_medium")]
            selected = next((entry for entry in entries if entry["path"] == protocol["source_filename"]), None)
            if selected is None:
                write_json(HERE/"source_candidates.json", candidates)
                raise FileNotFoundError("Exact official training HDF5 absent; see source_candidates.json")
            record = dict(url=self.url, filename=selected["path"], bytes=int(selected["size"]),
                          retrieved_utc=datetime.now(timezone.utc).isoformat(), metadata_api=api,
                          official_ant_files=[dict(path=x["path"], bytes=x.get("size")) for x in candidates])
            write_json(path, record)
        if record["url"] != self.url:
            raise ValueError("Saved range cache source identity differs")
        self.size = record["bytes"]
        return record

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        origin = (0, self.position, self.size)[whence]
        if origin+offset < 0:
            raise ValueError("Negative HDF5 seek")
        self.position = origin+offset
        return self.position

    def block(self, start):
        if start in self.cache:
            self.cache.move_to_end(start)
            return self.cache[start]
        end = min(start+BLOCK, self.size)
        path = self.directory/f"{start}_{end}.bin"
        if path.exists():
            data = path.read_bytes()
            if len(data) != end-start:
                raise ValueError("Cached source byte range has wrong length")
        else:
            data = self.download(self.url, (start, end))
            path.write_bytes(data)
        self.cache[start] = data
        while len(self.cache) > 32:  # At most2MiB of application block cache.
            self.cache.popitem(last=False)
        return data

    def read(self, size=-1):
        size = self.size-self.position if size < 0 else min(size, self.size-self.position)
        result = bytearray()
        while size:
            start = self.position//BLOCK*BLOCK
            offset = self.position-start
            data = self.block(start)
            length = min(size, len(data)-offset)
            result.extend(data[offset:offset+length])
            self.position += length
            size -= length
        return bytes(result)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def layout(dataset):
    plist = dataset.id.get_create_plist()
    filters = []
    for index in range(plist.get_nfilters()):
        code, flags, values, name = plist.get_filter(index)
        filters.append(dict(id=code, flags=flags, values=list(values), name=name.decode()))
    return dict(shape=list(dataset.shape), dtype=str(dataset.dtype), chunks=dataset.chunks,
                compression=dataset.compression, filters=filters,
                total_stored_bytes="not scanned: would traverse the entire chunk index")


def rgb_hwc(array):
    if array.ndim != 4 or array.dtype != np.uint8:
        raise ValueError("Expected source uint8 RGB image batch")
    if array.shape[-1] == 3:
        return array, "source_HWC_unchanged"
    if array.shape[1] == 3:
        return array.transpose(0, 2, 3, 1), "source_CHW_transposed_to_HWC"
    raise ValueError("Unknown source RGB layout")


def acquire(inspect_only=False):
    protocol = json.loads((HERE/"protocol.json").read_text())
    reader = RangeFile(protocol)
    report = dict(status="started", protocol=protocol, scope=dict(torch_model_loaded=False,
        environments=0, optimizers=0, evaluation_tasks_used=False), episodes=[], goals=[])
    started = time.monotonic()
    previous = {}
    if not inspect_only and (HERE/"data_report.json").exists():
        previous_report = json.loads((HERE/"data_report.json").read_text())
        if previous_report["protocol"] != protocol:
            raise ValueError("Cannot resume a different fixed selection")
        archive = HERE/"attempt_reports"
        archive.mkdir(exist_ok=True)
        (archive/f"attempt{len(list(archive.glob('attempt*.json'))):03d}.json").write_bytes((HERE/"data_report.json").read_bytes())
        previous = {entry["episode_id"]: entry for entry in previous_report["episodes"]+previous_report["goals"]}
    try:
        report["source"] = reader.metadata(protocol)
        with h5py.File(reader, "r", driver="fileobj", rdcc_nbytes=1024*1024) as source:
            required = ("ep_len", "ep_offset", "pixels", "action", "xy", "qpos", "qvel")
            if any(key not in source for key in required):
                raise KeyError("Original training file missing required keys; actual="+str(list(source)))
            report["source_columns"] = list(source)
            report["source_layout"] = {key: layout(source[key]) for key in required}
            lengths = np.asarray(source["ep_len"][:10], dtype=np.int64)
            offsets = np.asarray(source["ep_offset"][:10], dtype=np.int64)
            if len(lengths) != 10 or np.any(lengths <= 0):
                raise ValueError("Need the first10 actual complete source episode records")
            report["first_ten_episode_lengths"] = lengths.tolist()
            report["first_ten_episode_offsets"] = offsets.tolist()
            write_json(HERE/"inspection.json", report)
            print(json.dumps(dict(phase="layout_ready", lengths=lengths.tolist(),
                                 source_bytes=reader.size, payload_bytes=reader.ledger["payload_bytes"])), flush=True)
            if inspect_only:
                report["status"] = "layout_inspected_no_episode_material_saved"
            else:
                output_path = HERE/"ant_activity_data.h5"
                with h5py.File(output_path, "a") as output:
                    output.attrs["schema"] = "ant_activity_factual_replay_v1"
                    output.attrs["source_url"] = protocol["source_url"]
                    for episode_id in range(10):
                        goal = episode_id >= 8
                        count = 1 if goal else min(int(lengths[episode_id]), 351)
                        offset = int(offsets[episode_id])
                        local = np.array([0]) if goal else np.arange(0, count, 5)
                        rows = offset+local
                        group_path = ("goals/" if goal else "episodes/")+str(episode_id)
                        if group_path in output:
                            existing = output[group_path]
                            saved = json.loads(existing.attrs["record_json"]) if "record_json" in existing.attrs else previous.get(episode_id)
                            if saved is not None:
                                assert existing.attrs["source_episode_id"] == episode_id and existing.attrs["source_offset"] == offset
                                for field, spec in saved["fields"].items():
                                    assert list(existing[field].shape) == spec["shape"] and str(existing[field].dtype) == spec["dtype"]
                                np.testing.assert_array_equal(existing["raw_indices"][:], local)
                                np.testing.assert_array_equal(existing["source_rows"][:], rows)
                                existing.attrs["complete"] = True
                                existing.attrs["record_json"] = json.dumps(saved)
                                report["goals" if goal else "episodes"].append(saved)
                                print(json.dumps(dict(phase="episode_reused", episode=episode_id)), flush=True)
                                continue
                            # Only an incomplete local acquisition group is regenerated.
                            del output[group_path]
                        pixels, conversion = rgb_hwc(source["pixels"][offset:offset+count:5])
                        qpos = source["qpos"][rows]
                        qvel = source["qvel"][rows]
                        proprio = np.concatenate((qpos[:, 2:], qvel), axis=-1).astype(np.float32)
                        if pixels.shape[1:] != (64, 64, 3) or proprio.shape[-1] != 27:
                            raise ValueError("Source native Ant RGB/proprio shape mismatch")
                        group = output.create_group(group_path)
                        group.attrs.update(source_episode_id=episode_id, source_offset=offset,
                            original_episode_length=int(lengths[episode_id]), declared_raw_budget=350,
                            censored_before_raw350=bool(not goal and count < 351),
                            split="goal" if goal else ("fit" if episode_id < 6 else "development"),
                            rgb_conversion=conversion)
                        values = dict(pixels=pixels, proprio=proprio, qpos=qpos, qvel=qvel,
                                      raw_indices=local, source_rows=rows, sampled_xy=source["xy"][rows])
                        entry = dict(episode_id=episode_id, source_offset=offset, source_length=int(lengths[episode_id]),
                                     sampled_local_raw_indices=local.tolist(), rgb_conversion=conversion,
                                     split=str(group.attrs["split"]))
                        if not goal:
                            raw_actions = source["action"][offset:offset+count]
                            if raw_actions.ndim != 2 or raw_actions.shape[-1] != 8:
                                raise ValueError("Source primitive action must have8 channels")
                            block_count = len(local)-1
                            controls = raw_actions[:block_count*5]
                            if not np.isfinite(controls).all():
                                raise ValueError("Actual supervised control block contains nonfinite source values")
                            values.update(raw_xy=source["xy"][offset:offset+count], raw_actions=raw_actions,
                                raw_row_indices=np.arange(count), actions=controls.reshape(block_count, 5, 8),
                                unpaired_raw_actions=raw_actions[block_count*5:])
                            for identity_key in ("step_idx", "ep_idx", "episode_idx"):
                                if identity_key in source:
                                    values["raw_source_"+identity_key] = source[identity_key][offset:offset+count]
                            entry.update(raw_rows=count, native_frames=len(local), native_blocks=block_count,
                                censored_before_raw350=count < 351,
                                raw_controls_in_supervised_blocks=block_count*5,
                                unpaired_source_action_rows=len(raw_actions)-block_count*5,
                                unpaired_actions_nonfinite_count=int((~np.isfinite(raw_actions[block_count*5:])).sum()))
                        for key, value in values.items():
                            group.create_dataset(key, data=value, compression="gzip", compression_opts=1)
                        entry["fields"] = {key: dict(shape=list(value.shape), dtype=str(value.dtype)) for key, value in values.items()}
                        group.attrs["complete"] = True
                        group.attrs["record_json"] = json.dumps(entry)
                        report["goals" if goal else "episodes"].append(entry)
                        output.flush()
                        write_json(HERE/"data_report.json", report)
                        print(json.dumps(dict(phase="episode_ready", episode=episode_id, goal=goal,
                                             payload_bytes=reader.ledger["payload_bytes"])), flush=True)
                report["status"] = "fixed_ant_training_material_ready"
                report["artifact"] = dict(path=str(output_path), bytes=output_path.stat().st_size)
                write_json(HERE/"goal_declarations.json", dict(schema="public_training_source_goal_declarations",
                    known_from_replay_start=True, original_behavior_intent_claim=False,
                    evaluation_task_pack_used=False,
                    goals=[dict(goal_id=index, source_episode_id=episode_id, local_raw_index=0,
                        source_row=int(offsets[episode_id]), hdf5_group="goals/"+str(episode_id),
                        fields=dict(rgb="pixels", xy="sampled_xy", proprio="proprio", qpos="qpos", qvel="qvel"))
                        for index, episode_id in enumerate((8, 9))]))
    except BaseException as error:
        report.update(status="acquisition_failed_preserving_fixed_selection", error=type(error).__name__+": "+str(error),
                      traceback=traceback.format_exc())
        print(report["traceback"], flush=True)
    finally:
        reader.close()
        report["network_payload_bytes"] = reader.ledger["payload_bytes"]
        report["network_requests"] = reader.ledger["requests"]
        report["elapsed_seconds"] = time.monotonic()-started
        report["process_memory"] = psutil.Process().memory_info()._asdict()
        report["torch_imported"] = "torch" in sys.modules
        write_json(HERE/("inspection_result.json" if inspect_only else "data_report.json"), report)
    return 0 if report["status"] in ("fixed_ant_training_material_ready", "layout_inspected_no_episode_material_saved") else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only", action="store_true")
    raise SystemExit(acquire(parser.parse_args().inspect_only))
