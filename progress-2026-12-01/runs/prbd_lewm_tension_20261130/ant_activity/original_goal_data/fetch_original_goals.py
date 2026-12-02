"""Bounded reads of the official Ant probing file; no model or simulator."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback
from collections import deque

import h5py
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fetch_ant_activity as ranges
import fetch_ant_assignment as transport

# Reuse the existing exact Range/cache transport in this process, with a separate
# source identity, cache and ledger. No old mini artifacts are opened or changed.
ranges.HERE = HERE
transport.HERE = HERE
transport.PROTOCOL = {"maximum_coalesced_request_bytes": 512 * 1024}

SOURCE = "visual_antmaze_medium_probing_train.h5"
PROTOCOL = dict(
    source_repository="jepa-world-models/h-jepa", source_filename=SOURCE,
    source_url="https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/main/"+SOURCE,
    source_size_bytes=3373634511, network_payload_limit_bytes=256 * 1024**2,
    requested_type="stitch", requested_episode_count=4,
    source_episode_ids=[1555, 1556, 1557, 1558],
    selection="fixed first four after the 1555 explore episodes in the official collection config; original type not directly recorded in released HDF5; never selected by outcome",
    trajectory_type="stitch_assumed_from_official_collection_order_not_directly_verified",
    raw_rows=402, native_stride=5, native_rows=list(range(0, 402, 5)),
    controls=401, goal_semantics="original reset goal retained through the collected episode",
    uses_simulator=False, imports_torch=False, selection_uses_success=False,
)

MAZE = np.asarray([
    [1,1,1,1,1,1,1,1], [1,0,0,1,1,0,0,1],
    [1,0,0,1,0,0,0,1], [1,1,0,0,0,1,1,1],
    [1,0,0,1,0,0,0,1], [1,0,1,0,0,1,0,1],
    [1,0,0,0,1,0,0,1], [1,1,1,1,1,1,1,1],
], dtype=np.int8)


def plain(value):
    if isinstance(value, bytes): return value.decode()
    if isinstance(value, np.ndarray): return plain(value.tolist())
    if isinstance(value, np.generic): return plain(value.item())
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    return value


def save(name, value):
    (HERE/name).write_text(json.dumps(plain(value), indent=2, allow_nan=False)+"\n", encoding="utf-8")


def make_reader():
    metadata = dict(url=PROTOCOL["source_url"], filename=SOURCE,
        bytes=PROTOCOL["source_size_bytes"], retrieved_utc=datetime.now(timezone.utc).isoformat(),
        metadata_api="https://huggingface.co/api/datasets/jepa-world-models/h-jepa/tree/main?recursive=false&expand=false",
        size_already_verified_from_official_metadata=True)
    path = HERE/"source_metadata.json"
    if not path.exists(): save(path.name, metadata)
    reader = transport.CoalescedRangeFile(PROTOCOL)
    reader.metadata(PROTOCOL)
    return reader


def inspect(source):
    return dict(root_attributes=dict(source.attrs),
        columns={key:dict(layout=ranges.layout(source[key]), attributes=dict(source[key].attrs)) for key in source},
        episode_count=len(source["ep_len"]),
        episode_lengths=source["ep_len"][:], episode_offsets=source["ep_offset"][:])


def bfs(goal):
    result = np.full(MAZE.shape, -1, dtype=np.int16)
    goal = tuple(map(int, goal))
    if MAZE[goal] != 0: raise ValueError("Recorded goal is not a free cell")
    result[goal] = 0
    queue = deque([goal])
    while queue:
        i,j = queue.popleft()
        for di,dj in ((-1,0),(0,-1),(1,0),(0,1)):
            ni,nj = i+di,j+dj
            if 0 <= ni < 8 and 0 <= nj < 8 and MAZE[ni,nj] == 0 and result[ni,nj] < 0:
                result[ni,nj] = result[i,j]+1
                queue.append((ni,nj))
    return result


def direction_check(xy, goal_xy, recorded):
    # Exact published oracle neighbor order and 4m cell geometry; compatibility
    # evidence only, never used to select/replace episodes or supply policy input.
    errors=[]
    for point,goal,direction in zip(xy[:-1],goal_xy[:-1],recorded[:-1]):
        ij=np.floor((point+4+2)/4).astype(int)[::-1]
        gij=np.floor((goal+4+2)/4).astype(int)[::-1]
        distances=bfs(gij)
        best=tuple(ij)
        for di,dj in ((-1,0),(0,-1),(1,0),(0,1)):
            ni,nj=ij[0]+di,ij[1]+dj
            if 0 <= ni < 8 and 0 <= nj < 8 and distances[ni,nj] >= 0 and distances[ni,nj] < distances[best]:
                best=(ni,nj)
        target=np.asarray([best[1]*4-4,best[0]*4-4])
        delta=target-point
        expected=delta/(np.linalg.norm(delta)+1e-6)
        errors.append(float(np.linalg.norm(expected-direction)))
    return dict(rows_compared=len(errors),maximum_direction_l2_error=max(errors),
                mean_direction_l2_error=float(np.mean(errors)),supports_type_identity=False)


def acquire_episode(source, metadata, episode_id, output):
    length=int(metadata["episode_lengths"][episode_id])
    offset=int(metadata["episode_offsets"][episode_id])
    if length != 402: raise ValueError("Fixed original full episode must contain402 frames")
    rows=slice(offset,offset+length)
    native=np.arange(0,length,5)
    fields={key:source[key][rows] for key in
        ("action","direction","ep_idx","id","step_idx","success","reward","terminated","truncated",
         "xy","init_ij","init_xy","goal_ij","goal_xy","qpos","qvel","proprio")}
    np.testing.assert_array_equal(fields["step_idx"], np.arange(length))
    np.testing.assert_array_equal(fields["ep_idx"], np.full(length,episode_id))
    np.testing.assert_array_equal(fields["qpos"][:,:2],fields["xy"])
    np.testing.assert_allclose(fields["proprio"],np.concatenate((fields["qpos"],fields["qvel"]),axis=-1),rtol=0,atol=1e-6)
    for key in ("goal_xy","goal_ij","init_xy","init_ij"):
        np.testing.assert_array_equal(fields[key],np.broadcast_to(fields[key][0],fields[key].shape))
    goal=source["goal"][rows]
    goal_constant=bool(np.all(goal==goal[0]))
    if not goal_constant: raise ValueError("Original reset goal RGB changes within fixed episode")
    pixels=source["pixels"][offset:offset+length:5]
    final_rgb=source["pixels"][offset+length-1]
    raw_proprio=np.concatenate((fields["qpos"][:,2:],fields["qvel"]),axis=-1).astype(np.float32)
    controls=fields["action"][:-1]
    if not np.isfinite(controls).all(): raise ValueError("Actual401 controls contain nonfinite values")
    if np.any(np.abs(controls)>1): raise ValueError("Published collector action exceeds its [-1,1] clipping")
    positives=np.flatnonzero(fields["success"][1:]>0)+1
    distance=np.linalg.norm(fields["xy"]-fields["goal_xy"],axis=-1)
    geometric=distance[1:]<=1.0
    if not np.array_equal(geometric,fields["success"][1:]>0):
        raise ValueError("Saved original success differs from published <=1m post-control criterion")
    ij=fields["init_ij"][0].astype(int)
    cell_distance=int(bfs(fields["goal_ij"][0])[tuple(ij)])
    entry=dict(source_episode_id=episode_id,source_offset=offset,source_length=length,
        trajectory_type=PROTOCOL["trajectory_type"],goal_rgb_constant_all_402_rows=goal_constant,
        goal_xy_constant_all_402_rows=True,init_goal_bfs_cell_distance=cell_distance,
        stitch_distance4_compatible=cell_distance==4,direction_compatibility=direction_check(fields["xy"],fields["goal_xy"],fields["direction"]),
        native_frames=len(native),complete_five_control_blocks=80,tail_controls=1,
        successful_at_raw0=bool(fields["success"][0]>0),first_success_control=None if not len(positives) else int(positives[0]),
        original_goal_hit_by_401_controls=bool(len(positives)),goal_proprio_available=False,
        last_action_placeholder_nonfinite_count=int((~np.isfinite(fields["action"][-1])).sum()),
        minimum_goal_distance_raw1_401=float(distance[1:].min()),goal_xy=fields["goal_xy"][0].tolist(),
        init_xy=fields["init_xy"][0].tolist(),source_id_unique=np.unique(fields["id"]).tolist())
    group=output.create_group(f"episodes/{episode_id}")
    group.attrs.update(complete=False,source_episode_id=episode_id,source_offset=offset,
        original_episode_length=length,trajectory_type=PROTOCOL["trajectory_type"],goal_proprio_available=False)
    values=dict(pixels=pixels,proprio=raw_proprio[native],raw_indices=native,source_rows=offset+native,
        goal_rgb=goal[0],final_rgb=final_rgb,final_proprio=raw_proprio[-1],raw_actions=fields["action"],
        actions=controls[:400].reshape(80,5,8),tail_actions=controls[400:],raw_proprio=raw_proprio,
        raw_source_proprio=fields.pop("proprio"),raw_row_indices=np.arange(length))
    values.update({"raw_"+key:value for key,value in fields.items() if key!="action"})
    for key,value in values.items(): group.create_dataset(key,data=value,compression="gzip",compression_opts=1)
    entry["fields"]={key:dict(shape=list(value.shape),dtype=str(value.dtype)) for key,value in values.items()}
    group.attrs.update(record_json=json.dumps(entry),complete=True)
    output.flush()
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    HERE.mkdir(parents=True, exist_ok=True)
    save("protocol.json", PROTOCOL)
    reader = make_reader()
    started = time.monotonic()
    report = dict(status="started", protocol=PROTOCOL)
    try:
        with h5py.File(reader, "r", driver="fileobj", rdcc_nbytes=1024**2) as source:
            metadata = inspect(source)
            save("source_inspection.json", metadata)
            print(json.dumps(plain(dict(phase="metadata", root_attributes=metadata["root_attributes"],
                column_attributes={k:v["attributes"] for k,v in metadata["columns"].items() if v["attributes"]},
                columns=list(source), episode_count=metadata["episode_count"],
                lengths_unique=np.unique(metadata["episode_lengths"]), payload_bytes=reader.ledger["payload_bytes"]))), flush=True)
            if args.inspect_only:
                report["status"] = "metadata_inspected_no_episode_payload_saved"
            else:
                report["episodes"]=[]
                artifact=HERE/"original_goal_samples.h5"
                with h5py.File(artifact,"x") as output:
                    output.attrs.update(schema="official_ant_original_goal_four_samples",complete=False,
                        protocol_json=json.dumps(PROTOCOL))
                    for episode_id in PROTOCOL["source_episode_ids"]:
                        entry=acquire_episode(source,metadata,episode_id,output)
                        report["episodes"].append(entry)
                        save("data_report.json",report)
                        print(json.dumps(dict(phase="episode_saved",episode=episode_id,
                            first_success_control=entry["first_success_control"],
                            goal_constant=entry["goal_rgb_constant_all_402_rows"],payload_bytes=reader.ledger["payload_bytes"])),flush=True)
                    output.attrs["complete"]=True
                report.update(status="four_fixed_original_goal_episodes_saved",artifact=str(artifact),artifact_bytes=artifact.stat().st_size)
    except BaseException as error:
        report.update(status="stopped_preserving_source_and_selection", error=type(error).__name__+": "+str(error),traceback=traceback.format_exc())
        raise
    finally:
        reader.close()
        report.update(network_payload_bytes=reader.ledger["payload_bytes"], network_requests=reader.ledger["requests"],
            elapsed_seconds=time.monotonic()-started, process_memory=psutil.Process().memory_info()._asdict(),
            torch_imported="torch" in sys.modules)
        save("inspection_report.json" if args.inspect_only else "data_report.json", report)
    return 0


if __name__ == "__main__": raise SystemExit(main())
