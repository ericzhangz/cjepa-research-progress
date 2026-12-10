"""Frozen native LeWM calls shared by GILE training and closed-loop evaluation."""
import importlib.util
import json

import torch
from torch import nn
from torchvision.transforms.functional import resize
from torchvision.transforms import InterpolationMode

from fourroom_host import FourRoomRolloutHost
from lewm_host import ACTION_BLOCK, ACTION_MEAN, ACTION_STD, ASSETS, AUTHOR_SOURCE, ROOT


class FrozenLeWM(nn.Module):
    frameskip = ACTION_BLOCK
    action_dim = 2 * ACTION_BLOCK

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        _, self.history_length, self.latent_dim = model.predictor.pos_embedding.shape
        device = next(model.parameters()).device
        self.register_buffer("action_mean", torch.tensor(mean, device=device, dtype=torch.float32))
        self.register_buffer("action_std", torch.tensor(std, device=device, dtype=torch.float32))
        self.eval()

    @torch.no_grad()
    def encode_rgb(self, images):
        """Native float/ImageNet normalization and resize, followed by projected CLS."""
        pixels = torch.as_tensor(images, device=self.action_mean.device)
        if pixels.ndim != 4 or pixels.shape[-1] != 3 or pixels.dtype != torch.uint8:
            raise ValueError("Expected uint8 [N,H,W,3] RGB observations")
        pixels = pixels.permute(0, 3, 1, 2).float().div(255)
        mean = pixels.new_tensor((.485, .456, .406))[None, :, None, None]
        std = pixels.new_tensor((.229, .224, .225))[None, :, None, None]
        pixels = resize((pixels-mean)/std, 224, interpolation=InterpolationMode.BILINEAR, antialias=True)
        return self.model.encode({"pixels": pixels[:, None]})["emb"][:, 0]

    def pack_actions(self, raw):
        raw = torch.as_tensor(raw, device=self.action_mean.device, dtype=self.action_mean.dtype)
        if raw.ndim < 3 or raw.shape[-2:] != (self.frameskip, 2):
            raise ValueError("Expected [...,frameskip,2] raw environment controls")
        return ((raw - self.action_mean) / self.action_std).flatten(-2)

    def unpack_actions(self, packed):
        if packed.shape[-1] != self.action_dim:
            raise ValueError("Expected ten normalized primitive-action coordinates")
        return packed.unflatten(-1, (self.frameskip, 2))*self.action_std + self.action_mean

    def action_embedding(self, packed):
        return self.model.action_encoder(packed)

    def predict(self, states, actions):
        """Preserve derivatives to the input states of the frozen predictor."""
        if (states.ndim != 3 or actions.ndim != 3 or states.shape[:2] != actions.shape[:2]
                or states.shape[-1] != self.latent_dim or actions.shape[-1] != self.action_dim
                or not 1 <= states.shape[1] <= self.history_length):
            raise ValueError("Expected aligned native latent/action windows [B,T,D] and [B,T,A]")
        return self.model.predict(states, self.action_embedding(actions))[:, -1]


def make_host(task: str, device: str):
    if task == "fourroom":
        return FourRoomRolloutHost(device).eval()
    if task == "pusht":
        model_dir = ASSETS / "model"
        mean, std = ACTION_MEAN, ACTION_STD
    elif task == "tworoom":
        model_dir = ROOT / "runs/prbd_official_protocols_20261119/tworoom"
        stats = json.loads((model_dir / "action_statistics.json").read_text(encoding="utf-8"))
        mean, std = stats["mean"], stats["std_sample_correction_1"]
    else:
        raise ValueError(f"Unknown LeWM task: {task}")
    spec = importlib.util.spec_from_file_location("gile_lewm_loader", ASSETS / "prepare_assets.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    model = loader.load_model(device, source=AUTHOR_SOURCE, model_dir=model_dir)
    return FrozenLeWM(model, mean, std)
