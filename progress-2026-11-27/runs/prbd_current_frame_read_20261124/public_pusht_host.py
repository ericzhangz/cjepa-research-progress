"""Offline official PhysiCalWorld Vanilla host on a real public training clip.

No author source files are modified. There is no synthetic-input smoke test,
training, validation sampling, planner, simulator, or output report here.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch


HERE = Path(__file__).resolve().parent
ASSETS = HERE / "public_assets"
AUTHOR = ASSETS / "physical-world-release"
DINO_SOURCE = ASSETS / "dinov2-reference"
DINO_WEIGHTS = Path("C:/Users/ASUS/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")
CHECKPOINT = ASSETS / "checkpoints/pusht/vanilla/next_frame_model.pth"
CONFIG = CHECKPOINT.with_name("next_frame_model_config.yaml")
HISTORY = HERE / "official_pusht_history.npz"
HISTORY_BINDING = HERE / "official_pusht_history.json"


@contextmanager
def offline_author_imports():
    """Use the pinned author DINO source locally and fail on any network call."""
    for name in ("models", "datasets", "runtime", "dinov2"):
        if name in sys.modules:
            raise RuntimeError(f"Import {name!r} already exists; run this host in a fresh Python process")
    sys.path[:0] = [str(AUTHOR), str(ASSETS / "python_packages")]
    original_hub_load = torch.hub.load
    def local_dino(repo, name, *args, **kwargs):
        from models.dino import DINOV2_REPO
        if repo != DINOV2_REPO or name != "dinov2_vits14" or kwargs.get("pretrained") is not False:
            raise RuntimeError("Unexpected Hub request; only the locally bound frozen DINO is permitted")
        return original_hub_load(str(DINO_SOURCE), name, *args, source="local", pretrained=False)
    def forbidden(*args, **kwargs):
        raise RuntimeError("Network access is disabled in the public-host check")
    with patch.object(torch.hub, "load", local_dino), \
            patch.object(socket.socket, "connect", forbidden), \
            patch.object(socket.socket, "connect_ex", forbidden), \
            patch("urllib.request.urlopen", forbidden), \
            patch("requests.sessions.Session.request", forbidden):
        yield


def load_public_host(device="cuda"):
    """Call inside offline_author_imports; this performs no model forward."""
    from runtime.checkpoints import load_world_model
    if not CHECKPOINT.is_file() or CHECKPOINT.stat().st_size != 335_011_357:
        raise FileNotFoundError("The public Vanilla checkpoint is not complete; resume download_public_host.py")
    for path in (CONFIG, DINO_SOURCE / "hubconf.py", DINO_WEIGHTS):
        if not path.is_file():
            raise FileNotFoundError(path)
    bound = OmegaConf.load(CONFIG)
    if (bound.frameskip, bound.num_hist, bound.num_pred, bound.action_emb_dim, bound.proprio_emb_dim) != (5, 3, 1, 10, 74):
        raise ValueError("Unexpected released Vanilla geometry")
    if not bound.normalize_action or bound.env.dataset.use_relative_acts or bound.env.dataset.velocity_mode != "zeros":
        raise ValueError("Unexpected public action/proprio convention")
    model, payload, bound = load_world_model(str(CHECKPOINT), str(CONFIG), str(DINO_WEIGHTS),
                                           device=device, load_decoder=False)
    model.eval().requires_grad_(False)
    if model.emb_dim != 468 or model.proprio_dim != 74 or model.action_dim != 10:
        raise ValueError("Restored host width differs from the released configuration")
    if tuple(model.proprio_encoder.patch_embed.weight.shape) != (74, 4, 1):
        raise ValueError("Unexpected proprio encoder")
    if tuple(model.action_encoder.patch_embed.weight.shape) != (10, 10, 1):
        raise ValueError("Unexpected packed-action encoder")
    if len(model.predictor.transformer.layers) != 6:
        raise ValueError("Unexpected predictor depth")
    metadata = {"checkpoint": str(CHECKPOINT), "config": str(CONFIG),
                "author_source": str(AUTHOR), "local_bound_dino_source": str(DINO_SOURCE),
                "dino_weights": str(DINO_WEIGHTS), "device": str(device),
                "torch": torch.__version__, "network_enabled": False,
                "host_width": model.emb_dim, "visual_width": model.encoder.emb_dim,
                "proprio_width": model.proprio_dim, "packed_action_width": model.action_dim,
                "num_hist": model.num_hist, "frameskip": int(bound.frameskip),
                "parameters_frozen": not any(p.requires_grad for p in model.parameters()),
                "serialized_epoch": payload.get("epoch"), "decoder_loaded": False}
    del payload
    return model, bound, metadata


def real_public_inputs(bound, history=HISTORY, binding=HISTORY_BINDING):
    """Use only the cohort reader's actual public training data and statistics."""
    from datasets.common import normalize, preprocess_rgb
    from datasets.pusht import PushTManifest, pusht_normalization
    if not history.is_file() or not binding.is_file():
        raise FileNotFoundError("The real public training history has not arrived; no substitute input is allowed")
    record = json.loads(binding.read_text(encoding="utf-8"))
    if record["status"] != "complete_public_history" or record["split"] != "training shard_00 only":
        raise ValueError("Require the completed, fixed public training history")
    manifest = PushTManifest(ASSETS / "pusht_manifest.json")
    if manifest.action_stats != record["normalization"]["action_absolute"]:
        raise ValueError("Cached manifest statistics differ from the real-history binding")
    normalization = pusht_normalization(manifest)
    with np.load(history, allow_pickle=False) as raw:
        rgb = raw["rgb"].copy()
        public = torch.from_numpy(raw["public_proprio_raw"].copy()).float()
        absolute = torch.from_numpy(raw["executed_absolute_actions"].copy()).float()
        rows = raw["rgb_global_rows"].copy()
        recorded_normalized = raw["executed_absolute_actions_normalized"].copy()
        recorded_proprio = raw["public_proprio_normalized"].copy()
        if not np.array_equal(raw["current_context_indices"], [5, 10, 15]) or not np.array_equal(raw["future_target_indices"], [20, 25, 30, 35]):
            raise ValueError("Unexpected public-history time alignment")
        if not np.array_equal(raw["executed_action_global_rows"], rows[:-1]):
            raise ValueError("Actions are not aligned with the action-before-successor convention")
    if len(rgb) != 36 or absolute.shape != (35, 2) or public.shape != (36, 4):
        raise ValueError("Require exactly the fixed 36-frame and 35-action public clip")
    if not torch.equal(public[:, 2:], torch.zeros_like(public[:, 2:])):
        raise ValueError("Released Vanilla expects raw zero-filled velocity")
    normalized_action = normalize(absolute, normalization["action_mean"], normalization["action_std"])
    normalized_public = normalize(public, normalization["proprio_mean"], normalization["proprio_std"])
    if not np.array_equal(normalized_action.numpy(), recorded_normalized) or not np.array_equal(normalized_public.numpy(), recorded_proprio):
        raise ArithmeticError("Author normalization does not reproduce the real-history binding")
    # Keep one additional real source frame for a subsequent arrival experiment.
    # The bare forecast below reads only native frames 1:4 as its root window.
    sampled = [0, 5, 10, 15, 20, 25, 30, 35]
    observation = {"visual": preprocess_rgb(rgb[sampled], int(bound.img_size)).unsqueeze(0),
                   "proprio": normalized_public[sampled].unsqueeze(0)}
    commands = normalized_action.reshape(1, 7, 10)
    if not all(torch.isfinite(value).all() for value in (*observation.values(), commands)):
        raise ValueError("Nonfinite actual public inputs")
    return observation, commands, {"rgb_global_rows": rows[sampled].tolist(),
                                   "source_episode": record["episode_id_in_shard"],
                                   "actual_root_global_row": int(rows[15]),
                                   "source_native_frame_indices": [0, 1, 2],
                                   "actual_root_native_frame_indices": [1, 2, 3],
                                   "actual_future_native_frame_indices": [4, 5, 6, 7],
                                   "last_frame_has_no_added_outgoing_action": True,
                                   "normalization_action_mean": normalization["action_mean"].tolist(),
                                   "normalization_action_std": normalization["action_std"].tolist(),
                                   "normalization_proprio_mean": normalization["proprio_mean"].tolist(),
                                   "normalization_proprio_std": normalization["proprio_std"].tolist()}


@torch.inference_mode()
def frozen_real_forward(model, observation, commands):
    """Bare author rollout: no future observed image enters the predicted path."""
    device = next(model.predictor.parameters()).device
    observation = {key: value.to(device) for key, value in observation.items()}
    commands = commands.to(device)
    root = {key: value[:, 1:4] for key, value in observation.items()}
    predicted, tokens = model.rollout(root, commands[:, 1:])
    target = model.encode_obs({key: value[:, 4:] for key, value in observation.items()})
    actual = {key: value[:, 3:] for key, value in predicted.items()}
    if actual["visual"].shape != (1, 4, 196, 384) or tokens.shape != (1, 7, 196, 468):
        raise ValueError("Unexpected bare-host rollout geometry")
    if not torch.isfinite(tokens).all():
        raise ArithmeticError("Nonfinite frozen public-host output")
    return {"full_rollout_token_shape": list(tokens.shape),
            "future_visual_shape": list(actual["visual"].shape),
            "future_proprio_shape": list(actual["proprio"].shape),
            "visual_MSE_by_H": (actual["visual"] - target["visual"]).square().mean((0, 2, 3)).cpu().tolist(),
            "proprio_embedding_MSE_by_H": (actual["proprio"] - target["proprio"]).square().mean((0, 2)).cpu().tolist(),
            "scope": "Single frozen public training clip; host execution check only, no predictive-benefit or held-out claim"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-only", action="store_true", help="Load frozen assets without any input or model forward")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    with offline_author_imports():
        model, bound, metadata = load_public_host(args.device)
        print(json.dumps({"frozen_host": metadata}, indent=2), flush=True)
        if not args.host_only:
            observation, commands, data = real_public_inputs(bound)
            print(json.dumps({"actual_public_input": data,
                              "bare_forward": frozen_real_forward(model, observation, commands)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
