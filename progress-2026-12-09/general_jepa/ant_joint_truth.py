"""Cache frozen AntMaze codes from the verified raw50 crossed physical replay."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


ROOT = Path(__file__).resolve().parents[1]
ANT_RUNTIME = ROOT / "runs/prbd_lewm_tension_20261130/ant_activity"
ANT_ARCHIVE = ANT_RUNTIME / "original_goal_data"
OUTPUT = ROOT / "general_jepa/results/ant_joint_predictive_20261209/TRUE_PATHS.pt"


@torch.no_grad()
def replay_ant_truth(host):
    """Replay every archived development tail and return real block-end codes."""
    from collect_activity_support import BUDGET, PREFIX, STRIDE, execute, integration_state, observe
    from ogbench.locomaze.maze import make_maze_env
    from replay_candidate import run_path

    if not isinstance(host.model.encoder.projector, torch.nn.Identity):
        raise ValueError("Expected exact visual coordinates in the published Ant fusion")
    source_dir = ANT_ARCHIVE / "activity_support_development"
    panel = source_dir / "crossed_raw50"
    protocol_file = panel / "protocol.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    query = protocol["query_raw"]
    deadline = protocol["deadline_raw"]
    sources = protocol["source_episodes"]
    histories, candidates, goal_ids = (protocol[key] for key in ("histories", "candidates", "goals"))
    if (query, deadline, STRIDE, len(sources), len(histories), len(candidates), len(goal_ids)) != (50, 350, 5, 4, 8, 8, 4):
        raise ValueError("Expected the locked development crossing at raw50 through raw350")
    raw_indices = np.arange(query + STRIDE, deadline + 1, STRIDE)
    os.environ.setdefault("MUJOCO_GL", "glfw")
    env = make_maze_env("ant", "maze", maze_type="medium", ob_type="pixels", render_mode=None,
                        width=64, height=64, camera_name="back", terminate_at_goal=False)
    env._ob_type, env._goal_tol = "states", 1.
    truth, roots, settled_by_root, successes_by_root = [], [], [], []
    diagonal_channels, diagonal_different, diagonal_max_ulp = 0, 0, 0
    start = time.perf_counter()
    public_path = source_dir / "public.h5"
    audit_path = source_dir / "audit.h5"
    labels_path = panel / "labels.h5"
    endpoints_path = panel / "raw55_observations.h5"
    goals_path = ANT_ARCHIVE / "goal_activity_learning.h5"
    try:
        with (h5py.File(public_path, "r") as public, h5py.File(audit_path, "r") as facts,
              h5py.File(labels_path, "r") as labels, h5py.File(endpoints_path, "r") as endpoints,
              h5py.File(goals_path, "r") as goal_archive, sdpa_kernel(SDPBackend.MATH)):
            if not all(archive.attrs["complete"] for archive in (public, facts, labels, endpoints)):
                raise ValueError("Expected complete crossed observation and outcome archives")
            np.testing.assert_array_equal(labels["goal_source_episodes"][:], goal_ids)
            destinations = np.stack([goal_archive[f"episodes/{goal}/goal_xy"][:] for goal in goal_ids])
            for source in sources:
                path = f"episodes/{source}"
                group, states, reference, endpoint = public[path], facts[path], labels[path], endpoints[path]
                original_goal = states["goal_xy"][:]
                np.testing.assert_array_equal(original_goal, destinations[goal_ids.index(source)])
                env.cur_goal_xy = original_goal.copy()
                controls = [group[f"{candidate}/actions"][:].reshape(BUDGET, 8) for candidate in candidates]
                xy_archive = reference["raw_tail_xy"][:]
                for i, history in enumerate(histories):
                    track = group[str(history)]
                    np.testing.assert_array_equal(track["raw_indices"][:], np.arange(0, deadline + 1, STRIDE))
                    prefix = track["actions"][PREFIX // STRIDE:query // STRIDE].reshape(-1, 8)
                    replay = run_path(env, states["departure_state"][:], prefix,
                                      existing_renderer=env.custom_renderer)
                    if replay["error"] is not None or replay["completed_controls"] != len(prefix):
                        raise RuntimeError("Failed to restore the published factual prefix")
                    raw_history = states[f"{history}/raw_xy"][:query + 1]
                    np.testing.assert_array_equal(replay["xy"], raw_history[PREFIX:])
                    settled = (np.linalg.norm(raw_history[1:, None] - destinations, axis=-1) <= env._goal_tol).any(0)
                    np.testing.assert_array_equal(settled, reference["settled"][i])
                    root = integration_state(env)
                    image, body = observe(env)
                    np.testing.assert_array_equal(image, track["pixels"][query // STRIDE])
                    np.testing.assert_array_equal(body, track["proprio"][query // STRIDE])
                    z_root, _ = host.encode_rgb(image[None], body[None])
                    observed, successes = [], []
                    for j, candidate in enumerate(candidates):
                        restored = run_path(env, root, controls[j][:0], existing_renderer=env.custom_renderer)
                        np.testing.assert_array_equal(restored["initial_integration_state"], root)
                        images, bodies, positions = [], [], [restored["xy"][0]]
                        for offset, action in enumerate(controls[j][query:deadline], 1):
                            xy, _ = execute(env, action, original_goal)
                            positions.append(xy)
                            if offset % STRIDE == 0:
                                frame, proprio = observe(env)
                                images.append(frame)
                                bodies.append(proprio)
                        positions = np.asarray(positions)
                        np.testing.assert_array_equal(positions, xy_archive[i, j])
                        success = (np.linalg.norm(positions[1:, None] - destinations, axis=-1) <= env._goal_tol).any(0)
                        np.testing.assert_array_equal(success, reference["future_success"][i, j])
                        np.testing.assert_array_equal(images[0], endpoint["pixels"][i, j])
                        np.testing.assert_array_equal(bodies[0], endpoint["proprio"][i, j])
                        images, bodies = np.asarray(images), np.asarray(bodies)
                        if candidate == history:
                            diag = np.abs(images.astype(np.int16) - track["pixels"][query // STRIDE + 1:])
                            diagonal_max_ulp = max(diagonal_max_ulp, int(diag.max()))
                            if diagonal_max_ulp > 1:
                                raise ValueError("A rendered diagonal differs by more than one RGB quantization level")
                            diagonal_different += int(np.count_nonzero(diag))
                            diagonal_channels += diag.size
                            np.testing.assert_array_equal(bodies, track["proprio"][query // STRIDE + 1:])
                        latents, _ = host.encode_rgb(images, bodies)
                        if latents.shape != (len(raw_indices), 384) or latents.dtype != torch.float32 or not torch.isfinite(latents).all():
                            raise ValueError("Expected one finite 384D float32 native code per actual block-end")
                        observed.append(latents.cpu())
                        successes.append(success)
                    truth.append(torch.stack(observed))
                    roots.append(z_root[0].cpu())
                    settled_by_root.append(settled)
                    successes_by_root.append(np.stack(successes))
                print(json.dumps(dict(source=source, checked_full_paths=len(truth) * len(candidates))), flush=True)
    finally:
        if env.custom_renderer is not None:
            env.custom_renderer.close()
        env.close()

    from ant_host import CHECKPOINT, NORMALIZER

    return dict(
        schema="verified_ant_crossed_truth_v1",
        source_ids=torch.tensor(np.repeat(sources, len(histories))),
        history_ids=torch.tensor(np.tile(histories, len(sources))),
        candidate_ids=torch.tensor(candidates),
        goal_ids=torch.tensor(goal_ids),
        raw_indices=torch.tensor(raw_indices),
        true_latents=torch.stack(truth),
        root_latents=torch.stack(roots),
        settled=torch.from_numpy(np.stack(settled_by_root)),
        future_success=torch.from_numpy(np.stack(successes_by_root)),
        provenance=dict(
            split="activity_support_development", query_raw=query, deadline_raw=deadline,
            encoder_device=str(host.device), verified_full_paths=len(truth) * len(candidates),
            exact_checks=["raw45-to-raw50 factual observations and entire restored prefix XY",
                          "all raw50-to-raw350 XY and first-hit labels", "all raw55 RGB and proprio",
                          "all diagonal proprio"],
            diagonal_rgb=dict(total_channels=diagonal_channels, different_channels=diagonal_different,
                              max_ulp=diagonal_max_ulp),
            files=[path.relative_to(ROOT).as_posix() for path in (protocol_file, public_path, audit_path,
                                                                 labels_path, endpoints_path, goals_path,
                                                                 CHECKPOINT, NORMALIZER)],
            seconds=time.perf_counter()-start,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.setdefault("MUJOCO_GL", "glfw")
    sys.path.insert(0, str(ANT_RUNTIME))
    from ant_host import AntHost

    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75)
    payload = replay_ant_truth(AntHost(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(payload, stream)
    saved = torch.load(args.output, weights_only=True, map_location="cpu")
    for key, value in payload.items():
        if isinstance(value, torch.Tensor) and not torch.equal(value, saved[key]):
            raise ValueError(f"Saved AntMaze truth does not preserve {key}")
    print(json.dumps(dict(output=str(args.output), shape=list(saved["true_latents"].shape),
                          **saved["provenance"])), flush=True)


if __name__ == "__main__":
    main()
