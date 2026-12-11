"""Export the frozen Ant and FourRoom learning views without fabricating labels."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import torch

from general_jepa.native_revision_data import _validate, load_revision_data
from general_jepa.train_dual_clock_ant import PACKET, select_rows
from general_jepa.train_dual_clock_fourroom_offline import ARCHIVE, OUT, archive

ROOT = Path(__file__).resolve().parents[1]
ANT_BASE = ROOT / "runs/prbd_lewm_tension_20261130/ant_activity/original_goal_data"


def export_ant():
    original = load_revision_data(PACKET)
    rows = select_rows(original)
    packet = dict(task="ant", meta=deepcopy(original["meta"]), **rows)
    packet["meta"]["sources"] = _validate(packet)
    packet["meta"]["view"] = ("Twelve original-goal fixed menus selected by the locked "
                              "dual-clock source/history protocol; real observations remain masked")
    for split, folder in (("fit", "activity_support"), ("dev", "activity_support_development")):
        with h5py.File(ANT_BASE / folder / "crossed_raw50/labels.h5", "r") as labels:
            goals = labels["goal_source_episodes"][:].tolist()
            for row in rows[split]:
                stored = labels[f"episodes/{row['source']}"]
                idx = goals.index(row["goal_id"])
                assert np.array_equal(row["goal_hit"].numpy(),
                                      stored["future_success"][row["history"], :, idx])
                assert bool(row["goal_settled"]) == bool(stored["settled"][row["history"], idx])
    destination = OUT / "ANT_FIXED_MENU_DATA.pt"
    torch.save(packet, destination)
    restored = load_revision_data(destination)
    for split in ("fit", "dev"):
        for a, b in zip(rows[split], restored[split], strict=True):
            for key in ("goal", "history_latents", "history_actions", "candidate_actions",
                        "actual_first", "actual_later", "actual_later_mask", "goal_hit"):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    return destination


def export_fourroom():
    packets = []
    decision_keys = ("block_index", "raw_start", "raw_end", "candidates",
                     "native_index", "selected_index", "probabilities", "temperature",
                     "probe_indices", "probe_observations")
    for source in (7, 11):
        for repeat in range(4):
            original = torch.load(ARCHIVE / f"source{source:02d}_repeat{repeat}.pt",
                                  map_location="cpu", weights_only=True)
            full = original["episode"]
            decision, = [d for d in full["decisions"] if d["raw_start"] == 110]
            prefix = [dict(action=b["action"].clone(), observed=b["observed"].clone(),
                           raw_start=b["raw_start"], raw_end=b["raw_end"])
                      for b in full["blocks"][:22]]
            episode = {key: full[key] for key in
                       ("source", "repeat", "sampling_seed", "initial_anchor", "goal",
                        "success", "cost", "first_hit_raw", "raw_steps")}
            episode.update(blocks=prefix, decisions=[{key: decision[key] for key in decision_keys}])
            packets.append(dict(source=source, repeat=repeat, sampling_seed=original["sampling_seed"],
                                episode=episode))
    view = dict(schema="fourroom_raw110_training_view_v1", task="fourroom",
                description=("Training views of eight previously collected full episodes, "
                             "containing only factual raw0-110 prefixes, the raw110 candidate menu, "
                             "actual physical probes and the real original terminal result."),
                raw_decision=110, original_deadline=210, source_ids=[7, 11],
                original_behaviour="round_1 incremental_task_early 0.7 q + 0.2 native + 0.1 uniform",
                episodes=packets)
    destination = OUT / "FOURROOM_RAW110_DATA.pt"
    torch.save(view, destination)
    originals = archive()
    restored = archive(destination)
    for (old, old_d, old_b), (new, new_d, new_b) in zip(originals, restored, strict=True):
        assert (old["source"], old["repeat"], old["cost"], old_b) == (
            new["source"], new["repeat"], new["cost"], new_b)
        for left, right in zip(old["blocks"][:22], new["blocks"], strict=True):
            torch.testing.assert_close(left["action"], right["action"], rtol=0, atol=0)
            torch.testing.assert_close(left["observed"], right["observed"], rtol=0, atol=0)
        for key in ("candidates", "probabilities", "probe_indices", "probe_observations"):
            torch.testing.assert_close(old_d[key], new_d[key], rtol=0, atol=0)
        for key in ("selected_index", "native_index", "temperature", "block_index", "raw_start"):
            assert old_d[key] == new_d[key]
    return destination


def main():
    for path in (export_ant(), export_fourroom()):
        print(f"{path}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
