"""Trace the locked Ant raw5 reception through raw10 and into the original scorer."""
import json
from pathlib import Path
from statistics import mean
from time import monotonic

import h5py
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from learn_factual import AntHost, BUDGET, FactualPilot, HORIZON, load_episode


HERE = Path(__file__).resolve().parent
EPISODES = (48, 49)
GOALS = tuple(range(10, 42))
FIRST, ROOT = 1, 2
DATA = HERE / "ant_activity_extension.h5"
CHECKPOINT = HERE / "extension_learning" / "trained.pt"
OUTPUT = HERE / "paired_receipt_replay.json"
FIVE_STEP = 5


def summarize(rows):
    return {
        "rows": len(rows),
        "gain_l2_mean": mean(row["second_gain_l2"] for row in rows),
        "received_rms_mean": mean(row["second_received_rms"] for row in rows),
        "p_abs_diff_mean": mean(abs(row["probability_full"] - row["probability_replaced_gain"]) for row in rows),
        "brier_full": mean(row["brier_full"] for row in rows),
        "brier_replaced_gain": mean(row["brier_replaced_gain"] for row in rows),
        "brier_gain": mean(row["brier_replaced_minus_full"] for row in rows),
        "probability_changed": sum(row["probability_full"] != row["probability_replaced_gain"] for row in rows),
        "full_lower_risk": sum(row["brier_replaced_minus_full"] > 0 for row in rows),
        "full_higher_risk": sum(row["brier_replaced_minus_full"] < 0 for row in rows),
    }


def rms_difference(a, b):
    return (a.double() - b.double()).flatten(start_dim=1).square().mean(dim=1).sqrt()


@torch.no_grad()
def replay():
    start = monotonic()
    assert (BUDGET, HORIZON) == (350, 23)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(min(1., (4 * 1024 ** 3) / torch.cuda.get_device_properties(0).total_memory))
    host = AntHost(device)
    host.enable_entry_adapter()
    model = FactualPilot(host).to(device).eval()
    trained = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    parameters = {name: tensor for name, tensor in model.named_parameters() if tensor.requires_grad}
    if parameters.keys() != trained.keys():
        raise ValueError("Checkpoint does not match the original trainable scope")
    for name, parameter in parameters.items():
        parameter.copy_(trained[name])
    model.requires_grad_(False)
    del trained
    historical = {}
    for line in (HERE / "arrival_interaction_rows.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["raw"] == FIVE_STEP * ROOT and row["episode"] in EPISODES and row["goal_episode"] in GOALS:
            key = row["episode"], row["goal_episode"]
            if key in historical:
                raise ValueError("Repeated archive row")
            historical[key] = row
    if len(historical) != len(EPISODES) * len(GOALS):
        raise ValueError("Archive lacks the locked episode-goal panel")

    rows = []
    with h5py.File(DATA, "r") as data, sdpa_kernel(SDPBackend.MATH):
        goal_groups = [data[f"goals/{goal}"] for goal in GOALS]
        goal_codes = host.prepare_visual(np.stack([group["pixels"][0] for group in goal_groups]),
                                         np.stack([group["proprio"][0] for group in goal_groups])).base
        goal_xy = [group["sampled_xy"][0] for group in goal_groups]
        for episode_id in EPISODES:
            episode = load_episode(data[f"episodes/{episode_id}"], host, goal_xy)
            if episode is None:
                raise ValueError(f"Incomplete recording for episode {episode_id}")
            roots, diagnostic = model.paired_receipt_roots(episode, FIRST, ROOT, goal_codes, return_diagnostics=True)
            _, original, _, _ = model.replay(episode, ROOT, goal_codes)
            torch.testing.assert_close(roots["factual"], original, atol=0, rtol=0)
            gain = diagnostic["second_gain"]
            names = ("factual", "replaced_gain")
            pred_full, p_full = model.forecast(episode, ROOT, roots[names[0]], goal_codes)
            pred_replaced, p_replaced = model.forecast(episode, ROOT, roots[names[1]], goal_codes)
            p_full, p_replaced, y = (tensor.double() for tensor in (p_full, p_replaced, episode["y"]))
            metrics = torch.stack((
                (gain[names[0]].double() - gain[names[1]].double()).flatten(1).norm(dim=1),
                rms_difference(roots[names[0]], roots[names[1]]),
                rms_difference(pred_full[:, 0], pred_replaced[:, 0]),
                rms_difference(pred_full[:, -1], pred_replaced[:, -1]),
                p_full, p_replaced, (y - p_full).square(), (y - p_replaced).square(),
                (p_replaced - p_full) * (p_replaced + p_full - 2 * y),
            ), dim=1)
            fields = ("second_gain_l2", "second_received_rms", "h1_rms", "h23_rms", "probability_full",
                      "probability_replaced_gain", "brier_full", "brier_replaced_gain", "brier_replaced_minus_full")
            for goal, success, first_hit, values in zip(
                    GOALS, y.tolist(), episode["first"], metrics.cpu().tolist(), strict=True):
                old = historical[episode_id, goal]
                if (bool(success), first_hit) != (old["success"], old["first_hit"]):
                    raise ValueError(f"Changed outcome at episode {episode_id}, goal {goal}")
                original_probability = old["probability_correct_current"]
                error = abs(values[4] - original_probability)
                if error > 1e-5 + 1e-5 * abs(original_probability):
                    raise ArithmeticError(f"Historical forecast mismatch at episode {episode_id}, goal {goal}")
                rows.append(dict(episode=episode_id, goal=goal, success=bool(success),
                                 first_hit=first_hit, historical_full_abs_error=error, **dict(zip(fields, values))))
    torch.cuda.synchronize()
    result = dict(first_raw=FIVE_STEP * FIRST, second_raw=FIVE_STEP * ROOT,
                  forecast_end_raw=FIVE_STEP * (ROOT + HORIZON), deadline_raw=BUDGET,
                  ordered_rows=rows, all=summarize(rows),
                  by_episode={str(i): summarize([r for r in rows if r["episode"] == i]) for i in EPISODES},
                  by_outcome={name: summarize([r for r in rows if r["success"] == success])
                              for name, success in (("hit", True), ("never_hit", False))},
                  archive_full_max_abs_error=max(r["historical_full_abs_error"] for r in rows),
                  max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(), seconds=monotonic() - start)
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with OUTPUT.open("x", encoding="utf-8") as file:
        file.write(content)
    print(json.dumps({k: v for k, v in result.items() if k != "ordered_rows"}, indent=2))


if __name__ == "__main__":
    replay()
