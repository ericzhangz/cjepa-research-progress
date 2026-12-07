"""Extract a deterministic no-label, +25-step panel from the released H-JEPA val.

This utility does not create environment transitions or consume success labels.
The released file has only 21 trajectories; the output is not a >=32 panel.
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
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    # PyTables supports the release's Blosc filter without changing environments.
    with tables.open_file(args.source, mode="r") as f:
        offsets, lengths = f.root.ep_offset[:], f.root.ep_len[:]
        eligible = np.flatnonzero(lengths >= 26)
        if len(eligible) != len(lengths):
            raise ValueError("not every source trajectory has a full 25-step future")
        # One fixed segment per trajectory; no selection by outcome or metric.
        images = np.stack([f.root.pixels[int(offset):int(offset) + 26] for offset in offsets])
        states = np.stack([f.root.state[int(offset):int(offset) + 26] for offset in offsets])
        actions = np.stack([f.root.action[int(offset):int(offset) + 25] for offset in offsets])
        episode = np.asarray([f.root.episode_idx[int(offset)] for offset in offsets], dtype=np.int64)
    np.savez_compressed(args.output, rgb=images, state=states, actions=actions, episode=episode)
    print(json.dumps(dict(source=str(args.source), output=str(args.output), episodes=len(episode),
                          raw_start=0, goal_offset=25, frame_count=26)))


if __name__ == "__main__":
    main()
