"""Predeclared, no-training PushT baselines on an externally supplied held-out panel.

Task NPZ: rgb [N,2,H,W,3], state [N,26,7], episode [N].  The adjacent
JSON manifest must assert provenance and separation from the native checkpoint's
pretraining, the former 0--7 panel, and all local fitting data.  This assertion
must be supported by source split information, not numerical similarity alone.
The sampler/training interface never uses the physical state in this file.
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/prbd_lewm_tension_20261130"
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "activity_jepa_convex_pusht_20261205/pusht_mini"))
from lewm_context import LatentContext

ARMS = ("native_lewm_endpoint", "pure_euclidean_path", "warmstart_euclidean_path")


def load_panel(path, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("source", "split", "pretraining_exclusion_evidence", "local_fit_exclusion_evidence", "panel_exclusion_evidence"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError(f"Missing verifiable panel provenance field: {key}")
    if manifest.get("independent_of_host_pretraining") is not True:
        raise ValueError("Refusing to label panel as unseen by the pretrained host")
    with np.load(path, allow_pickle=False) as source:
        rgb, states, episodes = (source[k].copy() for k in ("rgb", "state", "episode"))
    n = len(episodes)
    if n < 32 or rgb.ndim != 5 or rgb.shape[:2] != (n, 2) or rgb.shape[-1] != 3 or states.shape != (n, 26, 7):
        raise ValueError("Panel must contain >=32 RGB start/goal pairs and 26 recorded seven-component states per trajectory")
    if len(np.unique(episodes)) != n or not np.isfinite(states).all():
        raise ValueError("Panel must have distinct episode identifiers and finite states")
    return [dict(episode=int(episodes[i]), rgb=rgb[i], state=states[i]) for i in range(n)], manifest


def path_cost(predicted, goal):
    value = 0.5 * (predicted - goal[:, None]).square().sum(-1)
    return value[:, -1] + 0.2 * value[:, :-1].sum(-1)


def plan(host, context, goal, generator, warm, arm):
    mean = goal.new_zeros((5, host.action_dim))
    if arm in ("native_lewm_endpoint", "warmstart_euclidean_path") and warm is not None:
        mean[:len(warm)] = warm
    scale = torch.ones_like(mean)
    for _ in range(15):
        noise = torch.randn((128, 5, host.action_dim), generator=generator, dtype=goal.dtype)
        candidates = noise.to(goal.device) * scale + mean
        candidates[0] = mean
        predicted = context.repeat_interleave(128).rollout(candidates, host.predict)
        goals = goal.expand(128, -1)
        costs = native.native_cost(host, predicted, goal) if arm == ARMS[0] else path_cost(predicted, goals)
        if not torch.isfinite(costs).all():
            raise FloatingPointError("nonfinite candidate cost")
        elite = candidates[torch.topk(costs, 13, largest=False).indices]
        mean, scale = elite.mean(0), elite.std(0, correction=0)
    return mean


def summarize_success(flags, initial_success=False):
    flags = np.asarray(flags, dtype=bool)
    if flags.shape != (50,):
        raise ValueError("must have one success value per raw step")
    first = 0 if initial_success else (int(np.flatnonzero(flags)[0]) + 1 if flags.any() else None)
    final = bool(flags[-1])
    dwell = None if first is None else float(flags[max(first - 1, 0):].mean())
    # Descriptive outcomes only: these do not establish contact or a local minimum.
    category = "never_hit" if first is None else ("hit_final_out" if not final else "final_in")
    return {"first_step": first, "first_hit": first is not None, "final_success": final,
            "dwell_ratio_after_first": dwell, "outcome_category": category}


@torch.no_grad()
def run_case(PushT, host, task, interval, arm):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    generator = torch.Generator(device="cpu").manual_seed(0)
    env, image = native.reset_task(PushT, task)
    try:
        goal_state = task["state"][25]
        goal = host.encode_rgb(task["rgb"][-1:])
        context = LatentContext.start(host.encode_rgb(image[None]), host.history_length)
        initial = native.success_record(env, goal_state, env._get_obs())
        states, successes, commands = [env._get_obs().copy()], [], []
        warm, replans = None, 0
        while len(commands) < 50:
            choice = plan(host, context, goal, generator, warm, arm)
            replans += 1
            count = min(interval // 5, (50 - len(commands)) // 5)
            for index in range(count):
                action = choice[index:index + 1]
                for command in host.unpack_actions(action)[0].cpu().numpy():
                    _, _, terminated, truncated, _ = env.step(command)
                    current = env._get_obs().copy()
                    hit = native.success_record(env, goal_state, current)["success"]
                    if bool(terminated) != hit or truncated:
                        raise AssertionError("environment and evaluation success disagree")
                    commands.append(command.copy())
                    states.append(current)
                    successes.append(hit)
                observation = host.encode_rgb(np.asarray(env.render(), dtype=np.uint8)[None])
                context = context.commit(action, observation)
            warm = choice[count:].detach()
        return {"episode": task["episode"], "h": interval, "arm": arm, "replans": replans,
                "reset_state_max_abs_error": float(np.max(np.abs(states[0] - task["state"][0]))),
                **summarize_success(successes, initial["success"])}, states, commands, successes
    finally:
        env.close()


def main():
    global native
    from gile_lewm import make_host
    import run_evaluation as native
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks, manifest = load_panel(args.panel, args.manifest)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("The predeclared local baseline requires CUDA")
    torch.cuda.set_per_process_memory_fraction(.75)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    PushT = native.load_environment_class()
    host = make_host("pusht", "cuda").eval().requires_grad_(False)
    args.output.mkdir(parents=True)
    protocol = dict(manifest=manifest, source_panel=str(args.panel), n=len(tasks), arms=ARMS,
                    h=[5, 15, 25], raw_budget=50, observation_interval=5,
                    cem=dict(candidates=128, iterations=15, elites=13, horizon_blocks=5, seed=0),
                    warm_start="native endpoint and warmstart path reuse unexecuted prior elite mean; pure path cold-starts",
                    comparison_caveat="native endpoint vs pure path changes both score and warm start; compare warmstart path for matched initialization",
                    dwell="mean raw success from first hit inclusive through raw50; undefined for no hit",
                    attribution="never_hit and hit_final_out are observable outcomes, not physical cause labels")
    (args.output / "PROTOCOL.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    start = time.perf_counter()
    all_rows = []
    with (args.output / "RESULTS.jsonl").open("x", encoding="utf-8") as log:
        for h in (5, 15, 25):
            for task in tasks:
                for arm in ARMS:
                    row, states, commands, successes = run_case(PushT, host, task, h, arm)
                    name = f"h{h:02d}_ep{task['episode']}_{arm}.npz"
                    np.savez_compressed(args.output / name, states=states, commands=commands, success=successes)
                    row["trace"] = name
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    all_rows.append(row)
                    print(json.dumps(row), flush=True)
    summary = []
    for h in (5, 15, 25):
        for arm in ARMS:
            rows = [x for x in all_rows if x["h"] == h and x["arm"] == arm]
            dwell = [x["dwell_ratio_after_first"] for x in rows if x["dwell_ratio_after_first"] is not None]
            summary.append(dict(h=h, arm=arm, n=len(rows), first=sum(x["first_hit"] for x in rows),
                                final=sum(x["final_success"] for x in rows),
                                mean_dwell_given_hit=float(np.mean(dwell)) if dwell else None,
                                never_hit=sum(x["outcome_category"] == "never_hit" for x in rows),
                                hit_final_out=sum(x["outcome_category"] == "hit_final_out" for x in rows)))
    (args.output / "SUMMARY.json").write_text(json.dumps(dict(summary=summary, seconds=time.perf_counter()-start), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
