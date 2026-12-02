"""Fixed Ant target-bank/behavior extension; CPU/HDF5/HTTP only."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback

import h5py
import numpy as np
import psutil

from fetch_ant_activity import RangeFile, layout, rgb_hwc, write_json

HERE = Path(__file__).resolve().parent
DATA = HERE/"ant_activity_extension.h5"
REPORT = HERE/"extension_data_report.json"


def old_files():
    names = ("ant_activity_data.h5", "goal_declarations.json", "labels.json", "verification.json",
             "data_report.json", "DATA_REPORT.md", "network.json")
    return {name: dict(bytes=(HERE/name).stat().st_size, mtime_ns=(HERE/name).stat().st_mtime_ns) for name in names}


def reader_for(protocol):
    reader = RangeFile(protocol)
    reader.ledger_path = HERE/"extension_network.json"
    reader.ledger = json.loads(reader.ledger_path.read_text()) if reader.ledger_path.exists() else dict(
        payload_bytes=0, requests=0, limit_bytes=protocol["network_payload_limit_bytes"], ranges=[],
        note="New extension HTTP response payload only; existing validated source ranges reused without charge")
    assert reader.ledger["limit_bytes"] == protocol["network_payload_limit_bytes"]
    reader.metadata(protocol)
    return reader


def read_record(source, episode_id, offset, length, is_goal, protocol):
    n = 1 if is_goal else min(351, length)
    local = np.array([0]) if is_goal else np.arange(0, n, 5)
    rows = offset+local
    pixels, conversion = rgb_hwc(source["pixels"][offset:offset+n:5])
    qpos, qvel = source["qpos"][rows], source["qvel"][rows]
    values = dict(pixels=pixels, qpos=qpos, qvel=qvel,
        proprio=np.concatenate((qpos[:, 2:], qvel), -1).astype(np.float32),
        sampled_xy=source["xy"][rows], raw_indices=local, source_rows=rows,
        raw_source_step_idx=source["step_idx"][offset:offset+n],
        raw_source_ep_idx=source["ep_idx"][offset:offset+n])
    np.testing.assert_array_equal(values["raw_source_step_idx"].reshape(-1), np.arange(n))
    np.testing.assert_array_equal(values["raw_source_ep_idx"].reshape(-1), np.full(n, episode_id))
    np.testing.assert_array_equal(values["sampled_xy"], qpos[:, :2])
    assert all(np.isfinite(values[key]).all() for key in ("qpos", "qvel", "proprio", "sampled_xy"))
    assert pixels.shape == (len(local), 64, 64, 3) and values["proprio"].shape == (len(local), 27)
    entry = dict(episode_id=episode_id, source_offset=offset, source_length=length,
        split="goal" if is_goal else ("fit" if episode_id in protocol["fit_episode_ids"] else "development"),
        rgb_conversion=conversion, local_raw_indices=local.tolist(), sampled_frames=len(local),
        source_step_and_episode_verified=True)
    if not is_goal:
        controls = source["action"][offset:offset+n]
        blocks = len(local)-1
        assert controls.shape == (n, 8) and np.isfinite(controls[:blocks*5]).all()
        values.update(raw_xy=source["xy"][offset:offset+n], raw_actions=controls,
            raw_row_indices=np.arange(n), actions=controls[:blocks*5].reshape(blocks, 5, 8),
            unpaired_raw_actions=controls[blocks*5:],
            source_terminal_action=source["action"][offset+length-1],
            source_terminal_step_idx=source["step_idx"][offset+length-1],
            source_terminal_ep_idx=source["ep_idx"][offset+length-1])
        np.testing.assert_array_equal(values["raw_xy"][local], values["sampled_xy"])
        entry.update(raw_rows=n, complete_native_blocks=blocks, censored_before_raw350=n < 351,
            raw0_action_finite=bool(np.isfinite(controls[0]).all()),
            raw350_action_finite=bool(np.isfinite(controls[350]).all()) if n > 350 else None,
            source_terminal_local_raw_index=length-1,
            source_terminal_action_all_nan=bool(np.isnan(values["source_terminal_action"]).all()))
    entry["fields"] = {key: dict(shape=list(value.shape), dtype=str(value.dtype)) for key, value in values.items()}
    return values, entry


def verify_local_and_distribution(protocol, report):
    result = dict(status="verified_fixed_ant_extension", goals=[], episodes=[], distance_panels={})
    with h5py.File(DATA, "r") as data:
        assert sorted(map(int, data["goals"])) == protocol["goal_episode_ids"]
        assert sorted(map(int, data["episodes"])) == protocol["behavior_episode_ids"]
        goal_xy, goal_rgb = [], []
        for goal_id in protocol["goal_episode_ids"]:
            g = data[f"goals/{goal_id}"]
            assert g["pixels"].shape == (1, 64, 64, 3) and g["proprio"].shape == (1, 27)
            assert int(np.asarray(g["raw_source_step_idx"][:]).reshape(-1)[0]) == 0
            assert int(np.asarray(g["raw_source_ep_idx"][:]).reshape(-1)[0]) == goal_id
            np.testing.assert_array_equal(g["proprio"][:], np.concatenate((g["qpos"][:, 2:], g["qvel"][:]), -1).astype(np.float32))
            np.testing.assert_array_equal(g["sampled_xy"][:], g["qpos"][:, :2])
            xy = g["sampled_xy"][0]
            goal_xy.append(xy)
            goal_rgb.append(g["pixels"][0])
            result["goals"].append(dict(source_episode_id=goal_id, source_row=int(g.attrs["source_offset"]), xy=xy.tolist()))
        goal_xy = np.stack(goal_xy)
        pairwise = np.linalg.norm(goal_xy[:, None]-goal_xy[None], axis=-1)
        pair = pairwise[np.triu_indices(len(goal_xy), 1)]
        rgb_duplicate_pairs = [[protocol["goal_episode_ids"][i], protocol["goal_episode_ids"][j]]
            for i in range(len(goal_rgb)) for j in range(i) if np.array_equal(goal_rgb[i], goal_rgb[j])]
        result["goal_distribution"] = dict(count=len(goal_xy), xy_min=goal_xy.min(0).tolist(),
            xy_max=goal_xy.max(0).tolist(), xy_mean=goal_xy.mean(0).tolist(),
            xy_std=goal_xy.std(0).tolist(), unique_xy_count=len(np.unique(goal_xy, axis=0)),
            pair_distance_quantiles=np.quantile(pair, [0, .25, .5, .75, 1]).tolist(),
            pairs_within_goal_radius=int((pair <= 1).sum()), rgb_duplicate_pairs=rgb_duplicate_pairs)
        for episode_id in protocol["behavior_episode_ids"]:
            e = data[f"episodes/{episode_id}"]
            n = len(e["raw_xy"])
            indices = e["raw_indices"][:]
            np.testing.assert_array_equal(e["raw_source_step_idx"][:].reshape(-1), np.arange(n))
            np.testing.assert_array_equal(e["raw_source_ep_idx"][:].reshape(-1), np.full(n, episode_id))
            np.testing.assert_array_equal(e["raw_xy"][:][indices], e["qpos"][:, :2])
            np.testing.assert_array_equal(e["actions"][:].reshape(-1, 8), e["raw_actions"][:int(indices[-1])])
            np.testing.assert_array_equal(e["actions"][0, 0], e["raw_actions"][0])
            np.testing.assert_array_equal(e["proprio"][:], np.concatenate((e["qpos"][:, 2:], e["qvel"][:]), -1).astype(np.float32))
            assert int(np.asarray(e["source_terminal_step_idx"][()]).reshape(-1)[0]) == e.attrs["original_episode_length"]-1
            assert int(np.asarray(e["source_terminal_ep_idx"][()]).reshape(-1)[0]) == episode_id
            result["episodes"].append(dict(episode_id=episode_id, split=str(e.attrs["split"]),
                raw_rows=n, native_frames=len(indices), complete_native_blocks=len(e["actions"]),
                censored_before_raw350=n < 351, source_identity_xy_block_alignment_verified=True,
                raw0_action_finite=bool(np.isfinite(e["raw_actions"][0]).all()),
                terminal_action_all_nan=bool(np.isnan(e["source_terminal_action"][:]).all())))

        # Labels are calculated only after the complete, preselected library and behaviors exist.
        for panel_name, file_path, episode_ids in (("new_behavior", DATA, protocol["behavior_episode_ids"]),
                                                  ("historical_behavior_new_goals", HERE/"ant_activity_data.h5", list(range(8)))):
            records = []
            with h5py.File(file_path, "r") as source:
                for episode_id in episode_ids:
                    xy = source[f"episodes/{episode_id}/raw_xy"][:]
                    distance = np.linalg.norm(xy[:, None]-goal_xy[None], axis=-1)
                    hits = distance <= 1.0
                    for index, goal_id in enumerate(protocol["goal_episode_ids"]):
                        hit_steps = np.flatnonzero(hits[1:, index])+1
                        records.append(dict(episode_id=episode_id, goal_source_episode_id=goal_id,
                            at_target_raw0=bool(hits[0, index]), first_hit_raw1_350=int(hit_steps[0]) if len(hit_steps) else None,
                            reached_raw1_350=True if len(hit_steps) else (False if len(xy) == 351 else None),
                            minimum_observed_distance_raw1_350=float(distance[1:, index].min()) if len(xy)>1 else None,
                            observed_hit_raw_indices=hit_steps.tolist(), complete_budget_record=len(xy)==351))
            result["distance_panels"][panel_name] = dict(records=records, pairs=len(records),
                positive=sum(x["reached_raw1_350"] is True for x in records),
                negative=sum(x["reached_raw1_350"] is False for x in records),
                censored_unknown=sum(x["reached_raw1_350"] is None for x in records),
                at_target_raw0=sum(x["at_target_raw0"] for x in records),
                per_goal=[dict(goal_source_episode_id=g,
                    positive=sum(x["reached_raw1_350"] is True for x in records if x["goal_source_episode_id"] == g))
                    for g in protocol["goal_episode_ids"]])
            fit_ids = protocol["fit_episode_ids"] if panel_name == "new_behavior" else list(range(6))
            result["distance_panels"][panel_name]["per_split"] = split_counts(records, fit_ids)
    result.update(old_files_unchanged=old_files() == report["frozen_old_files"],
        new_http_payload_bytes=report["new_http_payload_bytes"], network_limit_bytes=protocol["network_payload_limit_bytes"],
        artifact_bytes=DATA.stat().st_size, torch_imported="torch" in sys.modules,
        scope="descriptive fixed training-source target coverage; no selection, model, environment, GPU or training")
    assert result["old_files_unchanged"] and not result["torch_imported"]
    write_json(HERE/"extension_verification.json", result)
    return result


def split_counts(records, fit_ids):
    output = {}
    for name, is_fit in (("fit", True), ("development", False)):
        rows = [row for row in records if (row["episode_id"] in fit_ids) == is_fit]
        output[name] = dict(pairs=len(rows), positive=sum(row["reached_raw1_350"] is True for row in rows),
            negative=sum(row["reached_raw1_350"] is False for row in rows),
            censored_unknown=sum(row["reached_raw1_350"] is None for row in rows),
            at_target_raw0=sum(row["at_target_raw0"] for row in rows))
    return output


def main():
    protocol = json.loads((HERE/"extension_protocol.json").read_text())
    reader = reader_for(protocol)
    previous = json.loads(REPORT.read_text()) if REPORT.exists() else None
    frozen = old_files() if previous is None else previous["frozen_old_files"]
    assert old_files() == frozen
    report = dict(status="started", protocol=protocol, frozen_old_files=frozen, episodes=[], goals=[],
        started_utc=datetime.now(timezone.utc).isoformat(), source_bytes=reader.size)
    if previous:
        assert previous["protocol"] == protocol
        archive = HERE/"extension_attempts"
        archive.mkdir(exist_ok=True)
        write_json(archive/f"attempt{len(list(archive.glob('attempt*.json'))):03d}.json", previous)
    started = time.monotonic()
    try:
        with h5py.File(reader, "r", driver="fileobj", rdcc_nbytes=1024*1024) as source, h5py.File(DATA, "a") as out:
            out.attrs["schema"] = "ant_activity_factual_replay_v1"
            out.attrs["source_url"] = protocol["source_url"]
            report["source_layout"] = {key: layout(source[key]) for key in
                ("ep_len", "ep_offset", "pixels", "action", "xy", "qpos", "qvel", "step_idx", "ep_idx")}
            lengths, offsets = source["ep_len"][:50], source["ep_offset"][:50]
            if len(lengths) != 50 or np.any(lengths <= 0):
                raise ValueError("Source lacks the predeclared first50 episode records")
            for is_goal, ids in ((True, protocol["goal_episode_ids"]), (False, protocol["behavior_episode_ids"])):
                for episode_id in ids:
                    path = ("goals/" if is_goal else "episodes/")+str(episode_id)
                    if path in out and out[path].attrs.get("complete", False):
                        group = out[path]
                        entry = json.loads(group.attrs["record_json"])
                        assert entry["source_offset"] == int(offsets[episode_id]) and entry["source_length"] == int(lengths[episode_id])
                        for name, spec in entry["fields"].items():
                            assert list(group[name].shape) == spec["shape"] and str(group[name].dtype) == spec["dtype"]
                    else:
                        if path in out:
                            del out[path]  # Recreate only a partial local group from the same fixed source rows.
                        values, entry = read_record(source, episode_id, int(offsets[episode_id]), int(lengths[episode_id]), is_goal, protocol)
                        group = out.create_group(path)
                        group.attrs.update(source_episode_id=episode_id, source_offset=entry["source_offset"],
                            original_episode_length=entry["source_length"], split=entry["split"],
                            declared_raw_budget=350, censored_before_raw350=entry.get("censored_before_raw350", False),
                            rgb_conversion=entry["rgb_conversion"])
                        if not is_goal:
                            group.attrs["source_terminal_local_raw_index"] = entry["source_terminal_local_raw_index"]
                        for name, value in values.items():
                            group.create_dataset(name, data=value, **(dict(compression="gzip", compression_opts=1) if value.ndim else {}))
                        group.attrs["record_json"] = json.dumps(entry)
                        group.attrs["complete"] = True
                        out.flush()
                    report["goals" if is_goal else "episodes"].append(entry)
                    write_json(REPORT, report)
                    print(json.dumps(dict(phase="record_ready", episode_id=episode_id, goal=is_goal,
                                          new_payload_bytes=reader.ledger["payload_bytes"])), flush=True)
        report["status"] = "fixed_ant_extension_ready"
        write_json(HERE/"extension_goal_declarations.json", dict(schema="public_training_source_goal_declarations",
            known_from_replay_start=True, original_behavior_intent_claim=False, evaluation_task_pack_used=False,
            goals=[dict(goal_id=index, source_episode_id=e["episode_id"], local_raw_index=0,
                source_row=e["source_offset"], hdf5_group=f"goals/{e['episode_id']}",
                fields=dict(rgb="pixels", xy="sampled_xy", proprio="proprio", qpos="qpos", qvel="qvel"))
                for index, e in enumerate(report["goals"])]))
    except BaseException as error:
        report.update(status="extension_failed_same_selection_preserved", error=type(error).__name__+": "+str(error),
                      traceback=traceback.format_exc())
        print(report["traceback"], flush=True)
    finally:
        reader.close()
        report.update(new_http_payload_bytes=reader.ledger["payload_bytes"], new_http_requests=reader.ledger["requests"],
            elapsed_seconds=time.monotonic()-started, process_memory=psutil.Process().memory_info()._asdict(),
            torch_imported="torch" in sys.modules, artifact_bytes=DATA.stat().st_size)
        assert report["new_http_payload_bytes"] <= protocol["network_payload_limit_bytes"]
        assert not report["torch_imported"]
        write_json(REPORT, report)
    if report["status"] != "fixed_ant_extension_ready":
        return 2
    result = verify_local_and_distribution(protocol, report)
    lines = ["# Fixed Ant target-bank and behavior extension", "",
        "Selection was locked before reading new values. Original ep0..9 artifacts are unchanged. "
        "All32 targets (sourceep10..41/raw0) and all8 new behaviors (ep42..49) are retained regardless of positions or labels.", "",
        f"New HTTP payload **{report['new_http_payload_bytes']:,} bytes** /64MiB cap; "
        f"artifact **{result['artifact_bytes']:,} bytes**; fetch elapsed **{report['elapsed_seconds']:.2f}s**. "
        f"Windows peak working set **{report['process_memory'].get('peak_wset', 0):,} bytes**. "
        "Only h5py/NumPy CPU work; Torch not imported. Existing exact-offset/length source ranges were reused; "
        "new transport has its own ledger, leaving the original network ledger unchanged.", "",
        "Behavior fields match the old HDF5 contract: dense raw_xy/raw_actions/raw_source_step_idx/raw_source_ep_idx; "
        "sampled HWC uint8 pixels/proprio27/qpos/qvel/raw_indices/source_rows/sampled_xy; ordered actions[blocks,5,8]; "
        "unpaired outgoing controls; separate original terminal action/step/episode metadata. "
        "Fit42..47 and development48..49 are distinct source episodes. Public budget350 is independent of source length.", "",
        "## Complete data checks", "", "|Episode|Split|Raw rows|Native frames|Complete blocks|Censored before350|",
        "|---:|---|---:|---:|---:|---|"]
    for e in result["episodes"]:
        lines.append(f"|{e['episode_id']}|{e['split']}|{e['raw_rows']}|{e['native_frames']}|{e['complete_native_blocks']}|{e['censored_before_raw350']}|")
    lines += ["", "True source step/episode IDs, XY versus qpos, native proprio merge, first outgoing action, "
        "every5-control block and source terminal identity passed. No episode crosses a source boundary. "
        "Source proprio29D is not silently used as native27D: native input is concat(qpos[2:],qvel).", "",
        "## Fixed target distribution", "", json.dumps(result["goal_distribution"], ensure_ascii=False), "",
        "|Source goal episode|XY|Hits/new8|Hits/historical8|", "|---:|---|---:|---:|"]
    for i, g in enumerate(result["goals"]):
        lines.append(f"|{g['source_episode_id']}|{g['xy']}|{result['distance_panels']['new_behavior']['per_goal'][i]['positive']}|"
                     f"{result['distance_panels']['historical_behavior_new_goals']['per_goal'][i]['positive']}|")
    lines += ["", "All positions and all pair labels are reported, never used to select/replace targets or behaviors. "
        "Initial raw0 target occupancy is separate from original-rule distance<=1.0 hits during raw1..350. "
        "Censored non-hits remain unknown, not failures. Per-pair observed hit masks and first hit times are in extension_verification.json.", ""]
    for name, panel in result["distance_panels"].items():
        lines.append(f"- {name}: {panel['pairs']} pairs; {panel['positive']} observed positives, {panel['negative']} "
                     f"complete-record negatives, {panel['censored_unknown']} censored unknown; {panel['at_target_raw0']} initially at target.")
    lines += ["", "These are declared off-policy training-source target coverage checks, not the behavior policy's original intent, "
        "not official xy_neutral goal renders, and not50-task evaluation or a learned-model result. "
        "The historical8/new-goal matrix is a separately declared analysis and does not rewrite old two-goal results. "
        "No class balancing, training, GPU work or new selection was performed."]
    (HERE/"EXTENSION_REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(dict(status=result["status"], new_http_payload_bytes=report["new_http_payload_bytes"],
                         new_behavior_labels={key: value for key, value in result["distance_panels"]["new_behavior"].items()
                                              if key in ("pairs", "positive", "negative", "censored_unknown")})), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
