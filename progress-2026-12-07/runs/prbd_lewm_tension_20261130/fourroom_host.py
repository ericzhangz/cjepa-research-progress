"""FourRoom LeWM checkpoint adapter for the shared predictive workspace.

The author's causal predictor has no arbitrary attention-mask argument. The
masked workspace call below executes its existing QKV, AdaLN and MLP weights
explicitly; the unmodified native predictor remains available for baseline
calls. No environment or training data is needed to load this adapter.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import v2

from lewm_host import NativeVisualSource

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "benchmark_runtime/H-JEPA"
ASSETS = HERE.parent / "prbd_fourroom_preflight_20261202/assets"


def masked_native_block(block, x, condition, mask):
    """Run an H-JEPA ConditionalBlock with explicit SDPA visibility.

    This is an adapter for an interface absent from the author's block, not
    a claim that the released predictor itself accepts a custom mask.
    """
    sm, cm, gm, sf, cf, gf = block.adaLN_modulation(condition).chunk(6, dim=-1)
    h = block.norm1(x) * (1 + cm) + sm
    attn = block.attn
    h = attn.norm(h)
    batch, count, _ = h.shape
    q, k, v = attn.to_qkv(h).chunk(3, dim=-1)
    def split(t):
        return t.reshape(batch, count, attn.heads, -1).transpose(1, 2)
    h = F.scaled_dot_product_attention(
        split(q), split(k), split(v), attn_mask=mask,
        dropout_p=attn.dropout if attn.training else 0.0, is_causal=False)
    h = h.transpose(1, 2).reshape(batch, count, -1)
    x = x + gm * attn.to_out(h)
    return x + gf * block.mlp(block.norm2(x) * (1 + cf) + sf)


class FourRoomHost(nn.Module):
    latent_dim = patch_dim = 192
    action_dim = 10
    frameskip = 5
    history_length = 3
    workspace_values_semantics = "fourroom_frozen_native_visual_projector_per_patch_with_fixed_batchnorm"
    workspace_batchnorm_semantics = "fourroom_fixed_running_statistics"

    def __init__(self, device="cpu", *, adaptation_mode="none"):
        super().__init__()
        if adaptation_mode not in ("none", "joint_predictor"):
            raise ValueError("Expected none or joint_predictor")
        for path in (ASSETS / "fourroom_lewm_object.ckpt", ASSETS / "normalizer.pt"):
            if not path.is_file():
                raise FileNotFoundError(path)
        for path in (RUNTIME / "h_jepa", RUNTIME):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        loaded = torch.load(ASSETS / "fourroom_lewm_object.ckpt", map_location="cpu", weights_only=False)
        self.model = loaded.get_level(1).to(device).eval().requires_grad_(False)
        self.model.interpolate_pos_encoding = True
        stats = torch.load(ASSETS / "normalizer.pt", map_location="cpu", weights_only=False)["stats"]["action"]
        self.register_buffer("action_mean", torch.as_tensor(stats["mean"], dtype=torch.float32, device=device).reshape(2))
        self.register_buffer("action_std", torch.as_tensor(stats["std"], dtype=torch.float32, device=device).reshape(2))
        if not bool(torch.isfinite(self.action_std).all()) or not bool((self.action_std > 0).all()):
            raise ValueError("Invalid FourRoom action normalization")
        self.adaptation_mode = adaptation_mode
        if adaptation_mode == "joint_predictor":
            self.model.predictor.requires_grad_(True)
        self.transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(.485, .456, .406), std=(.229, .224, .225)), v2.Resize(size=224)])

    @property
    def device(self):
        return self.action_mean.device

    def train(self, mode=True):
        super().train(False)
        return self

    @property
    def visual_positions(self):
        return self.model.encoder.encoder.embeddings.position_embeddings[:, 1:]

    def normalize_actions(self, raw):
        raw = torch.as_tensor(raw, dtype=self.action_mean.dtype, device=self.device)
        if raw.shape[-1] != 2:
            raise ValueError("Expected raw two-dimensional actions")
        return (raw - self.action_mean) / self.action_std

    def action_embedding(self, packed):
        if packed.shape[-1] != self.action_dim:
            raise ValueError("Expected normalized, packed five-action blocks")
        return self.model.action_embed(self.model.action_encoder(packed))

    def rgb_pixels(self, rgb):
        pixels = torch.as_tensor(rgb, device=self.device)
        if pixels.dtype != torch.uint8 or pixels.ndim != 4 or pixels.shape[-1] != 3:
            raise ValueError("Expected uint8 RGB [B,H,W,3]")
        return self.transform(pixels.permute(0, 3, 1, 2))

    def prepare_visual(self, rgb):
        pixels = self.rgb_pixels(rgb)
        output = self.model.encoder.encoder(pixels, interpolate_pos_encoding=True, output_hidden_states=True)
        cls = output.last_hidden_state[:, 0]
        return NativeVisualSource(output.hidden_states[-2], cls, self.model.encoder.projector(cls),
                                  output.last_hidden_state[:, 1:])

    def encode_rgb(self, rgb):
        source = self.prepare_visual(rgb)
        return source.base, source.patches

    def project_visual_patches(self, patches):
        if patches.ndim != 3 or patches.shape[-1] != self.patch_dim:
            raise ValueError("Expected native patch tokens [B,N,192]")
        projector = self.model.encoder.projector
        if any(m.training for m in projector.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)):
            raise RuntimeError("Native visual projector BatchNorm must use fixed statistics")
        b, n, d = patches.shape
        return projector(patches.reshape(b*n, d)).reshape(b, n, self.latent_dim)

    def advance_state(self, tokens, condition, *, attention_mask):
        if tokens.ndim != 3 or tokens.shape[-1] != self.latent_dim or condition.shape != tokens.shape:
            raise ValueError("Expected aligned rows and conditions [B,L,192]")
        if (attention_mask.dtype != torch.bool or attention_mask.device != tokens.device
                or attention_mask.shape != (tokens.shape[1], tokens.shape[1])
                or not bool(attention_mask.any(-1).all())):
            raise ValueError("Expected nonempty boolean visibility mask [L,L]")
        predictor = self.model.predictor.predictor
        transformer = predictor.transformer
        if not isinstance(transformer.input_proj, nn.Identity):
            raise ValueError("Workspace requires matching predictor input and hidden widths")
        hidden = predictor.dropout(tokens)
        condition = transformer.cond_proj(condition)
        for block in transformer.layers:
            hidden = masked_native_block(block, hidden, condition, attention_mask)
        return hidden

    def read_state_rows(self, state):
        if state.ndim != 3 or state.shape[-1] != self.latent_dim:
            raise ValueError("Expected native hidden rows [B,L,192]")
        predictor = self.model.predictor
        transformer = predictor.predictor.transformer
        hidden = transformer.output_proj(transformer.norm(state))
        b, n, d = hidden.shape
        return predictor.projector(hidden.reshape(b*n, d)).reshape(b, n, self.latent_dim)


class FourRoomRolloutHost(FourRoomHost):
    """Flat released LeWM with the three-frame diagnostic rollout interface."""

    @torch.no_grad()
    def encode_rgb(self, rgb):
        pixels = self.rgb_pixels(rgb)
        return self.model.encode({"pixels": pixels[:, None]})["embed_0"][:, 0]

    def pack_actions(self, raw):
        if raw.ndim < 3 or raw.shape[-2:] != (self.frameskip, 2):
            raise ValueError("Expected [...,frameskip,2] raw environment controls")
        return self.normalize_actions(raw).flatten(-2)

    def predict(self, states, actions):
        return self.model.predict(states, self.action_embedding(actions))[:, -1]
