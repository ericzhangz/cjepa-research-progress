"""Construct 32 predeclared evaluation tasks from the released 21-episode val.

Selection is independent of outcomes: raw0 from each of 21 trajectories, then
raw25 from source trajectories 0--10.  These are 32 tasks, NOT 32 independent
source trajectories. Physics state is solely for simulator reset/evaluation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.manifest.exists():
        raise FileExistsError("Refusing to overwrite a predeclared test panel")
    with tables.open_file(args.source, mode="r") as f:
        offsets, lengths = f.root.ep_offset[:], f.root.ep_len[:]
        if len(offsets) != 21 or min(lengths) < 51:
            raise ValueError("Expected the released 21 trajectories with at least 51 frames")
        selection = [(i, 0) for i in range(21)] + [(i, 25) for i in range(11)]
        images, states, source_ids = [], [], []
        for i, start in selection:
            absolute = int(offsets[i]) + start
            images.append(np.stack((f.root.pixels[absolute], f.root.pixels[absolute + 25])))
            states.append(f.root.state[absolute:absolute + 26])
            source_ids.append(int(f.root.episode_idx[absolute]))
    np.savez_compressed(args.output, rgb=np.stack(images), state=np.stack(states),
                        episode=np.arange(32), source_episode=np.asarray(source_ids),
                        source_start=np.asarray([s for _, s in selection]))
    manifest = {
        "source": "H-JEPA released pusht_expert_val.h5: https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/main/pusht_expert_val.h5",
        "split": "released validation asset; 32 start/goal evaluation cases from 21 source episodes",
        "pretraining_exclusion_evidence": "H-JEPA README separates LeWM pusht_expert_train from released pusht_expert_val; cross-source near-duplicates not ruled out",
        "local_fit_exclusion_evidence": "local recurrent fit uses PhysiCalWorld training-source trajectory assets, not H-JEPA validation asset; near-duplicates not ruled out",
        "panel_exclusion_evidence": "old panel uses LeWM pusht_expert_train prefix, not H-JEPA validation asset; no overlap of source files",
        "independent_of_host_pretraining": True,
        "selection": "21 raw0+25 cases followed by raw25+25 cases from first 11 source episodes; no selection by result",
        "statistical_limitation": "32 different evaluation cases, only 21 source episodes; 11 pairs share source trajectories and are correlated. Not 32 statistically independent source episodes.",
        "source_episodes": source_ids,
        "source_starts": [s for _, s in selection],
    }
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"cases": len(selection), "source_episodes": len(set(source_ids)), "output": str(args.output)}))


if __name__ == "__main__":
    main()
