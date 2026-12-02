"""Acquire fixed ep50..65 prefixes without labels, models or physics."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback
import re
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import psutil

from fetch_ant_activity import RangeFile, BLOCK, layout, write_json
from fetch_ant_extension import read_record

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE/"assignment_data_protocol.json").read_text())
DATA = HERE/PROTOCOL["output_filename"]
REPORT = HERE/"assignment_data_report.json"


class CoalescedRangeFile(RangeFile):
    """Batch adjacent missing pages only inside the actual HDF5 read span."""
    def __init__(self, protocol):
        super().__init__(protocol)
        self.transport_lock = threading.Lock()

    def download(self, url, expected=None):
        """Schannel curl avoids the observed urllib TLS handshake failure.

        Exact 206/Content-Range and payload caps remain mandatory. A failed
        signed URL is discarded; the next attempt resolves the public URL.
        Only three callers run concurrently, on disjoint missing cache pages.
        """
        if expected is None:
            return super().download(url, expected)
        start, end = expected
        for attempt in range(6):
            with self.transport_lock:
                if self.ledger['payload_bytes']+end-start > self.limit:
                    raise RuntimeError('Locked256MiB HTTP payload cap would be exceeded')
                row = dict(start=start, end_exclusive=end, received_bytes=0, transport='curl_schannel')
                self.ledger['ranges'].append(row)
                self.ledger['requests'] += 1
                request_url = self.transport_url or url+'?download=true'
            with tempfile.TemporaryDirectory(prefix='assignment_range_', dir=HERE) as temporary:
                output, headers = Path(temporary)/'body', Path(temporary)/'headers'
                command = ['curl.exe', '--location', '--fail', '--silent', '--show-error',
                    '--connect-timeout', '15', '--max-time', '45', '--range', f'{start}-{end-1}',
                    '--header', 'Accept-Encoding: identity', '--dump-header', str(headers),
                    '--output', str(output), '--write-out', '%{url_effective}', request_url]
                process = subprocess.run(command, capture_output=True)
                data = output.read_bytes() if output.exists() else b''
                text = headers.read_text(errors='replace') if headers.exists() else ''
                ranges = re.findall(r'^content-range:\s*(.*?)\s*$', text, re.I|re.M)
                exact = bool(ranges and ranges[-1] == f'bytes {start}-{end-1}/{self.size}')
                with self.transport_lock:
                    row.update(received_bytes=len(data), exit_code=process.returncode,
                               content_range=ranges[-1] if ranges else None)
                    self.ledger['payload_bytes'] += len(data)
                    if process.returncode == 0 and exact and len(data) == end-start:
                        self.transport_url = process.stdout.decode().strip()
                    else:
                        row['error'] = process.stderr.decode(errors='replace')[:500] or 'non-exact range'
                        self.transport_url = None
                    write_json(self.ledger_path, self.ledger)
                    if time.monotonic()-self.last_progress > 8:
                        print(json.dumps(dict(phase='range_read', payload_bytes=self.ledger['payload_bytes'],
                                              requests=self.ledger['requests'])), flush=True)
                        self.last_progress=time.monotonic()
                if self.ledger['payload_bytes'] > self.limit:
                    raise RuntimeError('Locked HTTP payload cap exceeded by concurrent response')
                if process.returncode == 0 and exact and len(data) == end-start:
                    return data
            time.sleep(min(attempt+1, 3))
        raise OSError('Six exact curl Range attempts failed; fixed source selection preserved')

    def store_range(self, bounds):
        start, stop = bounds
        blob = self.download(self.url, bounds)
        for page in range(start, stop, BLOCK):
            page_end = min(page+BLOCK, self.size)
            (self.directory/f'{page}_{page_end}.bin').write_bytes(blob[page-start:page_end-start])

    def prefetch_pixels(self, source, offsets, lengths):
        """Prefetch exactly the compressed chunks intersecting locked rows."""
        pixels = source['pixels']
        pages = set()
        for episode_id in PROTOCOL['behavior_episode_ids']:
            offset, length = int(offsets[episode_id]), min(351, int(lengths[episode_id]))
            chunks = {int(row//pixels.chunks[0]*pixels.chunks[0]) for row in range(offset, offset+length, 5)}
            for row in sorted(chunks):
                info = pixels.id.get_chunk_info_by_coord((row, 0, 0, 0))
                for page in range(info.byte_offset//BLOCK*BLOCK,
                                  (info.byte_offset+info.size-1)//BLOCK*BLOCK+BLOCK, BLOCK):
                    if not (self.directory/f'{page}_{min(page+BLOCK,self.size)}.bin').exists():
                        pages.add(page)
        groups = []
        for page in sorted(pages):
            if groups and groups[-1][1] == page and page-groups[-1][0] < PROTOCOL['maximum_coalesced_request_bytes']:
                groups[-1] = (groups[-1][0], min(page+BLOCK,self.size))
            else:
                groups.append((page,min(page+BLOCK,self.size)))
        print(json.dumps(dict(phase='prefetch_locked_pixel_chunks', missing_pages=len(pages),
                              requests=len(groups), workers=3)),flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(self.store_range, groups))

    def read(self, size=-1):
        length = self.size-self.position if size < 0 else min(size, self.size-self.position)
        if length > 0:
            start = self.position//BLOCK*BLOCK
            last = (self.position+length-1)//BLOCK*BLOCK
            while start <= last:
                end = min(start+BLOCK, self.size)
                if start in self.cache or (self.directory/f"{start}_{end}.bin").exists():
                    start += BLOCK
                    continue
                stop = start+BLOCK
                while stop <= last and stop-start < PROTOCOL["maximum_coalesced_request_bytes"]:
                    next_end = min(stop+BLOCK, self.size)
                    if stop in self.cache or (self.directory/f"{stop}_{next_end}.bin").exists():
                        break
                    stop += BLOCK
                stop = min(stop, self.size)
                blob = self.download(self.url, (start, stop))
                for page in range(start, stop, BLOCK):
                    page_end = min(page+BLOCK, self.size)
                    (self.directory/f"{page}_{page_end}.bin").write_bytes(blob[page-start:page_end-start])
                start = stop
        return super().read(size)


def frozen_files():
    names = ("ant_activity_data.h5", "ant_activity_extension.h5", "goal_declarations.json",
             "extension_goal_declarations.json", "network.json", "extension_network.json")
    return {name: dict(bytes=(HERE/name).stat().st_size, mtime_ns=(HERE/name).stat().st_mtime_ns) for name in names}


def get_reader():
    reader = CoalescedRangeFile(PROTOCOL)
    reader.ledger_path = HERE/"assignment_network.json"
    reader.ledger = json.loads(reader.ledger_path.read_text()) if reader.ledger_path.exists() else dict(
        payload_bytes=0, requests=0, limit_bytes=PROTOCOL["network_payload_limit_bytes"], ranges=[],
        note="New ep50..65 payload only; existing source pages reused, at most512KiB coalescing inside each HDF5 read")
    reader.metadata(PROTOCOL)
    return reader


def verify_local(report):
    result = dict(status="verified_independent_ep50_65_prefixes", episodes=[], goals_unchanged=True,
                  target_hit_labels_read_or_computed=False)
    with h5py.File(DATA, "r") as data, h5py.File(HERE/PROTOCOL["goal_source_file"], "r") as goal_source:
        assert sorted(map(int, data["episodes"])) == PROTOCOL["behavior_episode_ids"]
        assert sorted(map(int, data["goals"])) == PROTOCOL["goal_episode_ids"]
        for goal in PROTOCOL["goal_episode_ids"]:
            current, original = data[f"goals/{goal}"], goal_source[f"goals/{goal}"]
            assert set(current) == set(original)
            for field in original:
                np.testing.assert_array_equal(current[field][()], original[field][()])
        for episode_id in PROTOCOL["behavior_episode_ids"]:
            e = data[f"episodes/{episode_id}"]
            n = len(e["raw_xy"])
            index = e["raw_indices"][:]
            np.testing.assert_array_equal(index, np.arange(0, n, 5))
            np.testing.assert_array_equal(e["raw_source_step_idx"][:].reshape(-1), np.arange(n))
            np.testing.assert_array_equal(e["raw_source_ep_idx"][:].reshape(-1), np.full(n, episode_id))
            np.testing.assert_array_equal(e["raw_xy"][:], e["raw_qpos"][:, :2])
            np.testing.assert_array_equal(e["raw_qpos"][:][index], e["qpos"][:])
            np.testing.assert_array_equal(e["raw_qvel"][:][index], e["qvel"][:])
            np.testing.assert_array_equal(e["raw_proprio"][:][index], e["proprio"][:])
            np.testing.assert_array_equal(e["actions"][:].reshape(-1, 8), e["raw_actions"][:int(index[-1])])
            if len(e["actions"]):
                np.testing.assert_array_equal(e["actions"][0, 0], e["raw_actions"][0])
            assert n <= e.attrs["original_episode_length"] and e["pixels"].shape == (len(index), 64, 64, 3)
            result["episodes"].append(dict(episode_id=episode_id, split=str(e.attrs["split"]),
                source_offset=int(e.attrs["source_offset"]), source_length=int(e.attrs["original_episode_length"]),
                raw_rows=n, native_frames=len(index), complete_native_blocks=len(e["actions"]),
                censored_before_raw350=n<351, physical_source_identity_and_block_alignment_verified=True,
                raw235_state_and_115_outgoing_controls_available=n>=351))
    result.update(goal_count=32, old_files_unchanged=frozen_files()==report["frozen_source_artifacts"],
        new_http_payload_bytes=report["new_http_payload_bytes"], artifact_bytes=DATA.stat().st_size,
        torch_imported="torch" in sys.modules, physics_environments=0, models_loaded=0)
    assert result["old_files_unchanged"] and not result["torch_imported"]
    write_json(HERE/"assignment_data_verification.json", result)
    return result


def main():
    previous = json.loads(REPORT.read_text()) if REPORT.exists() else None
    baseline = previous["frozen_source_artifacts"] if previous else frozen_files()
    assert frozen_files() == baseline
    reader = get_reader()
    started = time.monotonic()
    report = dict(status="started", protocol=PROTOCOL, frozen_source_artifacts=baseline, episodes=[],
        started_utc=datetime.now(timezone.utc).isoformat(), source_bytes=reader.size,
        target_hit_labels_read_or_computed=False, physics_assignment="awaiting root execution specification")
    if previous:
        assert previous["protocol"] == PROTOCOL
        archive = HERE/"assignment_attempts"
        archive.mkdir(exist_ok=True)
        write_json(archive/f"attempt{len(list(archive.glob('attempt*.json'))):03d}.json", previous)
    try:
        with h5py.File(reader, "r", driver="fileobj", rdcc_nbytes=1024*1024) as source, h5py.File(DATA, "a") as out:
            out.attrs["schema"] = "ant_activity_factual_replay_v1"
            out.attrs["source_url"] = PROTOCOL["source_url"]
            out.attrs["goal_source_file"] = PROTOCOL["goal_source_file"]
            report["source_layout"] = {key: layout(source[key]) for key in
                ("pixels", "xy", "action", "qpos", "qvel", "step_idx", "ep_idx")}
            with h5py.File(HERE/PROTOCOL["goal_source_file"], "r") as goals:
                out.require_group("goals")
                for goal in PROTOCOL["goal_episode_ids"]:
                    path = f"goals/{goal}"
                    if path not in out:
                        goals.copy(path, out["goals"], name=str(goal))
            lengths, offsets = source["ep_len"][:66], source["ep_offset"][:66]
            assert len(lengths)==66 and np.all(lengths>0)
            reader.prefetch_pixels(source, offsets, lengths)
            for episode_id in PROTOCOL["behavior_episode_ids"]:
                path = f"episodes/{episode_id}"
                if path in out and out[path].attrs.get("complete", False):
                    entry = json.loads(out[path].attrs["record_json"])
                    assert entry["source_offset"] == int(offsets[episode_id]) and entry["source_length"] == int(lengths[episode_id])
                    for field, spec in entry["fields"].items():
                        assert list(out[path][field].shape)==spec["shape"] and str(out[path][field].dtype)==spec["dtype"]
                else:
                    if path in out: del out[path]
                    offset, length = int(offsets[episode_id]), int(lengths[episode_id])
                    values, entry = read_record(source, episode_id, offset, length, False, PROTOCOL)
                    n = entry["raw_rows"]
                    values["raw_qpos"] = source["qpos"][offset:offset+n]
                    values["raw_qvel"] = source["qvel"][offset:offset+n]
                    values["raw_proprio"] = np.concatenate((values["raw_qpos"][:, 2:], values["raw_qvel"]), -1).astype(np.float32)
                    assert np.isfinite(values["raw_qpos"]).all() and np.isfinite(values["raw_qvel"]).all()
                    entry["fields"] = {key: dict(shape=list(value.shape), dtype=str(value.dtype)) for key,value in values.items()}
                    e=out.create_group(path)
                    e.attrs.update(source_episode_id=episode_id, source_offset=offset, original_episode_length=length,
                        split=entry["split"], declared_raw_budget=350, censored_before_raw350=n<351,
                        rgb_conversion=entry["rgb_conversion"], source_terminal_local_raw_index=length-1)
                    for field,value in values.items():
                        e.create_dataset(field,data=value,**(dict(compression="gzip",compression_opts=1) if value.ndim else {}))
                    e.attrs["record_json"] = json.dumps(entry)
                    e.attrs["complete"] = True
                    out.flush()
                report["episodes"].append(entry)
                write_json(REPORT,report)
                print(json.dumps(dict(phase="episode_ready",episode_id=episode_id,new_payload_bytes=reader.ledger["payload_bytes"])),flush=True)
        report["status"]="independent_ep50_65_material_ready"
        declaration=json.loads((HERE/PROTOCOL["goal_declaration_source_file"]).read_text())
        assert [g["source_episode_id"] for g in declaration["goals"]]==PROTOCOL["goal_episode_ids"]
        write_json(HERE/"assignment_goal_declarations.json",declaration)
    except BaseException as error:
        report.update(status="same_selection_preserved_acquisition_failed",error=type(error).__name__+": "+str(error),traceback=traceback.format_exc())
        print(report["traceback"],flush=True)
    finally:
        reader.close()
        report.update(new_http_payload_bytes=reader.ledger["payload_bytes"],new_http_requests=reader.ledger["requests"],
            elapsed_seconds=time.monotonic()-started,process_memory=psutil.Process().memory_info()._asdict(),
            torch_imported="torch" in sys.modules,artifact_bytes=DATA.stat().st_size)
        write_json(REPORT,report)
    if report["status"]!="independent_ep50_65_material_ready": return 2
    result=verify_local(report)
    lines=["# Independent ordinary Ant prefixes ep50..65","",
        f"Fixed16episodes, fit50..61/development62..65, and unchanged32goals10..41. New artifact: `{DATA}`.","",
        f"NewHTTP payload{report['new_http_payload_bytes']:,}bytes; fetch{report['elapsed_seconds']:.2f}s; "
        f"artifact{result['artifact_bytes']:,}bytes; Windows peak working set{report['process_memory'].get('peak_wset',0):,}bytes.","",
        "The old dataset interface is preserved: episodes/<source_id> has sampled pixels(HWCuint8), native27D proprio, "
        "qpos/qvel, raw_indices/source_rows, dense raw_xy/raw_actions/source step/source episode, and actions[70,5,8] "
        "when complete. Extra raw_qpos/raw_qvel/raw_proprio retain all raw0..350 physical state for later assignments. "
        "These extra dense fields are replay/label material, not extra model observations. Goals/<10..41> are exact "
        "numeric copies from the frozen extension file and can also be read from that original file.","",
        "|Sourceepisode|Split|Rawrows|Nativeframes|Blocks|Censored|","|---:|---|---:|---:|---:|---|"]
    lines += [f"|{e['episode_id']}|{e['split']}|{e['raw_rows']}|{e['native_frames']}|{e['complete_native_blocks']}|{e['censored_before_raw350']}|" for e in result["episodes"]]
    lines += ["","True source IDs, XY/qpos, dense/sampled state equality, first control and every complete5-control block "
        "were checked. No episode/goal was replaced or selected by labels; target-hit labels were not read/computed. "
        "No old dataset/result was overwritten, no model/physics/GPU was run. Physical assignments wait for the root's separate protocol."]
    (HERE/"assignment_data_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(dict(status=result["status"],new_http_payload_bytes=report["new_http_payload_bytes"],artifact_bytes=result["artifact_bytes"])),flush=True)
    return 0


if __name__=="__main__": raise SystemExit(main())
