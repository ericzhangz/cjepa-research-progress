"""Original H-JEPA Ant LeWM with its native final-CLS reception location.

Raw RGB/proprio facts, five chronological controls, and the original predictor
share one checkpoint. Activity preparation is supplied as a visual key gain;
this module does not create an activity state, value model, or planner.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import v2 as transforms


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
AUTHOR = PARENT / 'benchmark_runtime/H-JEPA'
CHECKPOINT = PARENT / 'benchmark_assets/hjepa/ckpts/ant/ant_lewm/seed42/ant_lewm_object.ckpt'
NORMALIZER = CHECKPOINT.with_name('normalizer.pt')


@dataclass(frozen=True)
class AntVisualSource:
    """One arrived image; base is the independent original fused 384D fact."""

    tokens: torch.Tensor  # [B,257,192], original final visual block input
    cls: torch.Tensor  # [B,192], original final-normalized visual CLS
    base: torch.Tensor  # [B,384], original 256D pixel + 128D proprio fusion
    patches: torch.Tensor  # [B,256,192], original final-normalized patches
    proprio: torch.Tensor  # [B,128], original normalized-proprio encoder output


class AntHost(nn.Module):
    latent_dim = 384
    patch_dim = 192
    history_length = 3  # Native training capacity; official planning uses one.
    action_dim = 40
    raw_action_dim = 8
    image_size = 64
    frameskip = 5
    visual_heads = 3
    visual_head_dim = 64

    def __init__(self, device='cpu'):
        super().__init__()
        for directory in (AUTHOR/'h_jepa', AUTHOR):
            if str(directory) not in sys.path:
                sys.path.insert(0, str(directory))
        # The checkpoint is a single-level HJEPA wrapper. Avoid the author's
        # planning loader, which unconditionally moves the model to CUDA.
        wrapped = torch.load(CHECKPOINT, map_location='cpu', mmap=True, weights_only=False)
        if len(wrapped.jepas) != 1:
            raise ValueError('Expected the published single-level Ant LeWM')
        self.model = wrapped.jepas[0].to(device).eval().requires_grad_(False)
        artifact = torch.load(NORMALIZER, map_location='cpu', weights_only=False)
        for field in ('action', 'proprio'):
            stats = artifact['stats'][field]
            self.register_buffer(field+'_mean', torch.as_tensor(
                np.asarray(stats['mean']).reshape(-1), dtype=torch.float64, device=device))
            self.register_buffer(field+'_std', torch.as_tensor(
                np.asarray(stats['std']).reshape(-1), dtype=torch.float64, device=device))
        self.image_transform = transforms.Compose([
            transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=(.485, .456, .406), std=(.229, .224, .225)),
            transforms.Resize(size=self.image_size),
        ])
        vision = self.visual_encoder
        if (vision.config.hidden_size, vision.config.num_attention_heads,
                vision.config.patch_size, len(vision.layers)) != (192, 3, 4, 12):
            raise ValueError('Unexpected published Ant visual structure')
        if (self.action_mean.numel(), self.proprio_mean.numel()) != (8, 27):
            raise ValueError('Expected native 8D actions and 27D proprio normalizers')
        if bool((self.action_std <= 0).any() or (self.proprio_std <= 0).any()):
            raise ValueError('Native normalizer scales must be positive')
        self.entry_adapter = None
        self._entry_handle = None
        self._entry_enabled = True
        self.train(False)

    @property
    def device(self):
        return self.action_mean.device

    @property
    def adaptation_mode(self):
        return 'none' if self.entry_adapter is None else 'low_rank_entry'

    @property
    def visual_encoder(self):
        return self.model.encoder.pixel_encoder.encoder

    def train(self, mode=True):
        # Frozen BatchNorm/dropout remain in evaluation mode during adapter fit.
        super().train(False)
        return self

    def preprocess_rgb(self, rgb):
        pixels = torch.as_tensor(rgb, device=self.device)
        if pixels.dtype != torch.uint8 or pixels.ndim != 4 or pixels.shape[-1] != 3:
            raise ValueError('Expected raw uint8 RGB [B,H,W,3]')
        return self.image_transform(pixels.permute(0, 3, 1, 2))

    def _normalize(self, raw, field, width):
        value = torch.as_tensor(raw, device=self.device, dtype=torch.float32)
        if value.shape[-1] != width:
            raise ValueError(f'Expected raw {field} [...,{width}]')
        # StandardScaler transforms float32 input in place: subtract then divide,
        # each rounded back to float32 while using the saved float64 statistics.
        centered = (value.double()-getattr(self, field+'_mean')).float()
        return (centered.double()/getattr(self, field+'_std')).float()

    def normalize_actions(self, raw):
        return self._normalize(raw, 'action', 8)

    def normalize_proprio(self, raw):
        return self._normalize(raw, 'proprio', 27)

    def pack_actions(self, raw):
        """Normalize distinct raw controls before chronological 5x8 packing."""
        normalized = self.normalize_actions(raw)
        if normalized.ndim != 3 or normalized.shape[1] == 0 or normalized.shape[1] % self.frameskip:
            raise ValueError('Expected raw actions [B,T*5,8], complete blocks only')
        return normalized.reshape(normalized.shape[0], -1, self.action_dim)

    def action_embedding(self, packed):
        if packed.ndim != 3 or packed.shape[-1] != self.action_dim:
            raise ValueError('Expected normalized packed actions [B,T,40]')
        return self.model.action_embed(self.model.action_encoder(packed))

    def _proprio_embedding(self, raw, batch):
        normalized = self.normalize_proprio(raw)
        if normalized.shape != (batch, 27):
            raise ValueError('One RGB batch requires raw proprio [B,27]')
        stream = self.model.encoder.proprio_encoder
        return stream.projector(stream.encoder(normalized))

    def encode_rgb(self, rgb, proprio):
        """Return (original fused fact [B,384], native spatial tokens)."""
        output = self.visual_encoder(self.preprocess_rgb(rgb), interpolate_pos_encoding=True)
        visual = self.model.encoder.pixel_encoder.projector(output.last_hidden_state[:, 0])
        body = self._proprio_embedding(proprio, visual.shape[0])
        return self.model.encoder.projector(torch.cat((visual, body), -1)), output.last_hidden_state[:, 1:]

    def encode_visual_goal(self, rgb):
        """Published 256D pixel stream for tasks declaring only a goal image."""
        return self.model.encoder.pixel_encoder(self.preprocess_rgb(rgb))

    def prepare_visual(self, rgb, proprio):
        """Read one arrived real observation, not activity state or a query.

        A pre-hook retains only the final block input; no all-layer hidden-state
        archive or copy of the model is required. No tensor is detached.
        """
        captured = {}
        def capture(module, arguments):
            captured['tokens'] = arguments[0]
        handle = self.visual_encoder.layers[-1].register_forward_pre_hook(capture)
        try:
            output = self.visual_encoder(self.preprocess_rgb(rgb), interpolate_pos_encoding=True)
        finally:
            handle.remove()
        cls = output.last_hidden_state[:, 0]
        visual = self.model.encoder.pixel_encoder.projector(cls)
        body = self._proprio_embedding(proprio, cls.shape[0])
        base = self.model.encoder.projector(torch.cat((visual, body), -1))
        return AntVisualSource(captured['tokens'], cls, base, output.last_hidden_state[:, 1:], body)

    def read_visual(self, source, gain):
        """Return (z_plus [B,384], CLS [B,192]) through the original suffix.

        Bias-free patch-key response gains alter only the final visual CLS row.
        Full original source competition, projections, residuals, MLP and fusion
        are preserved. A native-attention delta gives exact zero-gain identity
        while retaining gradients at zero; there is no gain-value branch.
        """
        fused, cls, _ = self._read_visual(source, gain)
        return fused, cls

    def read_visual_with_moments(self, source, gain, gain_basis, value_basis):
        fused, _, moments = self._read_visual(source, gain, (gain_basis, value_basis))
        return fused, moments

    def _read_visual(self, source, gain, bases=None):
        if not isinstance(source, AntVisualSource):
            raise TypeError('Expected AntVisualSource')
        if gain.shape != (source.tokens.shape[0], 3, 1, 64):
            raise ValueError('Expected visual key gain [B,3,1,64]')
        if gain.device != source.tokens.device or gain.dtype != source.tokens.dtype:
            raise ValueError('Gain and source must share floating dtype and device')
        if not bool(torch.isfinite(gain).all()):
            raise ValueError('Visual gain must be finite')
        layer = self.visual_encoder.layers[-1]
        moments = None

        def receive_attention(attention, arguments, output):
            nonlocal moments
            hidden = arguments[0]
            def heads(value):
                return value.reshape(value.shape[0], value.shape[1], 3, 64).transpose(1, 2)
            q = heads(attention.q_proj(hidden[:, :1]))
            k, v = heads(attention.k_proj(hidden)), heads(attention.v_proj(hidden))
            response = heads(F.linear(hidden[:, 1:], attention.k_proj.weight))
            logits = (q @ k.transpose(-1, -2))*attention.scaling
            change = (q @ (gain*response).transpose(-1, -2))*attention.scaling
            change = F.pad(change, (1, 0))  # Original CLS key is never scaled.
            weights = (logits+change).softmax(-1)
            weights_delta = weights-logits.softmax(-1)
            if bases is not None:
                from lewm_host import native_read_moments
                moments = native_read_moments(weights, v, q, response, attention.scaling, *bases)
            delta = (weights_delta @ v).transpose(1, 2).reshape(hidden.shape[0], 1, 192)
            delta = F.linear(delta, attention.o_proj.weight)  # Existing output bias only once.
            attended = torch.cat((output[0][:, :1]+delta, output[0][:, 1:]), 1)
            return attended, output[1]
        handle = layer.attention.register_forward_hook(receive_attention)
        try:
            hidden = layer(source.tokens)
        finally:
            handle.remove()
        cls = self.visual_encoder.layernorm(hidden)[:, 0]
        visual = self.model.encoder.pixel_encoder.projector(cls)
        fused = self.model.encoder.projector(torch.cat((visual, source.proprio), -1))
        return fused, cls, moments

    def enable_entry_adapter(self):
        """Use the existing rank-eight adapter after native ConditionalBlock0."""
        if self.entry_adapter is None:
            if str(PARENT) not in sys.path:
                sys.path.insert(0, str(PARENT))
            from lewm_host import NativeEntryAdapter
            self.entry_adapter = NativeEntryAdapter().to(self.device)
            def adapt(module, arguments, output):
                return self.entry_adapter(output) if self._entry_enabled else output
            self._entry_handle = self.model.predictor.predictor.transformer.layers[0].register_forward_hook(adapt)
            self.train(False)
        return self.entry_adapter

    def predict_hidden(self, history, packed, *, reference=False):
        """One native forward -> (last 384D mean, same-forward 192D head input)."""
        if (history.ndim != 3 or history.shape[-1] != 384
                or not 1 <= history.shape[1] <= self.history_length):
            raise ValueError('Expected native history [B,T,384], 1<=T<=3')
        if packed.shape != (*history.shape[:2], 40):
            raise ValueError('Expected aligned normalized packed actions [B,T,40]')
        captured = {}
        def capture(module, arguments):
            captured['hidden'] = arguments[0].reshape(*history.shape[:2], 192)[:, -1]
        handle = self.model.predictor.projector.register_forward_pre_hook(capture)
        enabled = self._entry_enabled
        if reference:
            self._entry_enabled = False
        try:
            prediction = self.model.predict(history, self.action_embedding(packed))
        finally:
            handle.remove()
            self._entry_enabled = enabled
        return prediction[:, -1], captured['hidden']

    def predict(self, history, packed, *, reference=False):
        return self.predict_hidden(history, packed, reference=reference)[0]

    def predict_reference(self, history, packed):
        return self.predict(history, packed, reference=True)
