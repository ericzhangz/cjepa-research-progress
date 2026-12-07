"""Original LeWM PushT with spatial tokens and optional native adaptation.

No belief update, value function, planner or substitute dynamics lives here.
Run this file for a bounded real-data equality and differentiability check.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ASSETS = ROOT / "research_sources_2026-10-22/lewm_assets"
AUTHOR_SOURCE = ROOT / "research_sources_2026-11-03/lewm_representation/code"
CHECKPOINT = ASSETS / "model/weights.pt"
CONFIG = ASSETS / "model/config.json"
NATIVE_PANEL = ROOT / "runs/prbd_official_protocols_20261119/pusht_published_prefixes.npz"
# Literal float32 torch reduction from the full native action column, as in
# the author's utils.get_column_normalizer (finite rows; sample standard deviation).
ACTION_MEAN = (-0.007812565192580223, 0.006860686466097832)
ACTION_STD = (0.2084674835205078, 0.20674866437911987)
ACTION_BLOCK = 5


@dataclass(frozen=True)
class NativeVisualSource:
    """One arrived image's independent native source, ephemeral to its event.

    ``tokens`` are the complete input to the final visual block. ``cls`` and
    ``base`` are the independent zero-preparation fact and projected fact;
    ``patches`` are that same native encoding's final spatial tokens. This is
    an ephemeral image source, not a persistent history or activity state.
    SW reception uses ``patches`` and ``base`` through learned alignment;
    archived visual receivers also use the original final-block ``tokens``.
    """

    tokens: torch.Tensor  # [B,257,192] at the native 224-square resolution
    cls: torch.Tensor  # [B,192], final normalized zero-preparation CLS
    base: torch.Tensor  # [B,192], original projector(cls)
    patches: torch.Tensor  # [B,256,192], final zero-preparation spatial tokens


@dataclass(frozen=True)
class NativeReadMoments:
    """Projected moments of the same distribution that forms the received CLS."""

    value_gram: torch.Tensor  # [B,heads,r,r]: E[centered value * centered value.T]
    value_key: torch.Tensor  # [B,heads,r,r]: E[centered value * centered score.T]


@dataclass(frozen=True)
class NativeVisualKeyValue:
    """Patch keys and values from the same normalized final-block input."""

    key: torch.Tensor  # [B,3,256,64]
    value: torch.Tensor  # [B,3,256,64]


def native_read_moments(weights, value, query, key_response, scale, gain_basis, value_basis):
    """Project the native value/score relation under one committed CLS read."""
    heads, width = value.shape[1], value.shape[-1]
    if (gain_basis.ndim != 3 or gain_basis.shape[:2] != (heads, width)
            or gain_basis.shape[-1] < 1 or value_basis.shape != gain_basis.shape):
        raise ValueError("Expected matching native gain and value bases [heads,width,rank]")
    if any(x.device != value.device or x.dtype != value.dtype for x in (gain_basis, value_basis)):
        raise ValueError("Native bases and visual source must share dtype and device")
    patch_scores = (query * key_response * scale) @ gain_basis
    scores = F.pad(patch_scores, (0, 0, 1, 0))
    values = value @ value_basis
    scores = scores - weights @ scores
    values = values - weights @ values
    weighted_values_t = values.transpose(-1, -2) * weights
    return NativeReadMoments(weighted_values_t @ values, weighted_values_t @ scores)


class NativeEntryAdapter(nn.Module):
    """Fixed-budget tokenwise beta(h)=h+U V h after native block zero."""

    rank = 8

    def __init__(self):
        super().__init__()
        self.down = nn.Linear(192, self.rank, bias=False)
        self.up = nn.Linear(self.rank, 192, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden+self.up(self.down(hidden))


class LeWMHost(nn.Module):
    """Frozen F0 with an explicitly selected native prediction adaptation.

    ``predict`` accepts normalized, temporally packed native actions, not raw
    absolute cursor targets and not action embeddings. It returns the final
    next-state token from the causal three-frame predictor. The default is the
    original frozen model. Opt-in adaptation keeps a separate immutable F0;
    every preparation/ablation uses the same adapted consumer unless explicitly
    requesting ``reference=True``. ``adaptation_location="first"`` selects the
    first native ConditionalBlock for archived full-block learning. The default
    ``"last"`` preserves archived calls and their parameter names. These calls
    select ``adaptation_mode="legacy"``. New small-capacity learning explicitly
    selects ``adaptation_mode="low_rank_entry"``: a fixed rank-eight residual
    after the first native block, with every original weight and pred_proj
    frozen. No block index or rank is searched.

    ``adaptation_mode="joint_predictor"`` instead trains the actual complete
    original predictor and pred_proj in place. Objective visual coordinates
    remain frozen. This mode has no immutable F0 and rejects reference calls;
    same-weight outlet interventions consume this one trained predictor.
    """

    latent_dim = 192
    patch_dim = 192
    # Explicit reception metadata; these values preserve existing PushT
    # workspace checkpoint semantics.
    workspace_values_semantics = "frozen_native_visual_projector_per_patch_with_fixed_batchnorm"
    workspace_batchnorm_semantics = "fixed_running_statistics"
    history_length = 3
    action_dim = 10
    image_size = 224
    frameskip = ACTION_BLOCK

    def __init__(self, device: str | torch.device = "cuda", *, adapt_predictor: bool = False,
                 adaptation_location: str = "last", adaptation_mode: str | None = None):
        super().__init__()
        if adaptation_location not in ("first", "last"):
            raise ValueError("Predictor adaptation location must be 'first' or 'last'")
        if adaptation_mode is None:
            adaptation_mode = "legacy" if adapt_predictor else "none"
        if adaptation_mode not in ("none", "legacy", "low_rank_entry", "joint_predictor"):
            raise ValueError("Unknown native predictor adaptation mode")
        if adaptation_mode != "legacy" and adapt_predictor:
            raise ValueError("adapt_predictor=True selects legacy adaptation only")
        if adaptation_mode != "legacy" and adaptation_location != "last":
            raise ValueError("Selecting the first block requires adapt_predictor=True")
        for path in (CHECKPOINT, CONFIG, AUTHOR_SOURCE / "jepa.py", AUTHOR_SOURCE / "module.py"):
            if not path.is_file():
                raise FileNotFoundError(path)
        # Reuse the existing strict original state_dict loader. Its download
        # entry point is never called, and this performs no network or digest operation.
        spec = importlib.util.spec_from_file_location("_tension_lewm_asset_loader", ASSETS / "prepare_assets.py")
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        self.model = loader.load_model(str(device), source=AUTHOR_SOURCE)
        self.model.requires_grad_(False)
        self.register_buffer("action_mean", torch.tensor(ACTION_MEAN, device=device))
        self.register_buffer("action_std", torch.tensor(ACTION_STD, device=device))
        if tuple(self.model.predictor.pos_embedding.shape) != (1, self.history_length, self.latent_dim):
            raise ValueError("Unexpected native LeWM predictor geometry")
        if self.model.encoder.config.hidden_size != self.patch_dim:
            raise ValueError("Unexpected native LeWM encoder width")
        self.adaptation_mode = adaptation_mode
        self.adaptation_enabled = adaptation_mode != "none"
        self.adaptation_location = adaptation_location
        self.adapted_first_block = None
        self.adapted_last_block = None
        self.adapted_pred_proj = None
        self.entry_adapter = None
        if self.adaptation_mode == "legacy":
            # Copy the declared native block, with its original dimensions.
            # The original complete model stays frozen and independently callable.
            index = 0 if self.adaptation_location == "first" else -1
            block = deepcopy(self.model.predictor.transformer.layers[index]).requires_grad_(True)
            if self.adaptation_location == "first":
                self.adapted_first_block = block
            else:
                self.adapted_last_block = block
            self.adapted_pred_proj = deepcopy(self.model.pred_proj).requires_grad_(True)
        elif self.adaptation_mode == "low_rank_entry":
            self.entry_adapter = NativeEntryAdapter().to(device)
        elif self.adaptation_mode == "joint_predictor":
            # Current offline learning updates the actual complete consumer.
            # The encoder, action encoder and objective projector stay frozen;
            # there is intentionally no duplicate immutable F0 in this mode.
            self.model.predictor.requires_grad_(True)
            self.model.pred_proj.requires_grad_(True)
        self.train(False)

    @property
    def adapted_block(self):
        """The one copied native block; this property registers no duplicate weights."""
        return self.adapted_first_block if self.adaptation_location == "first" else self.adapted_last_block

    @property
    def prediction_head(self):
        """The actual native mean head, without a second registered alias."""
        return self.adapted_pred_proj if self.adaptation_mode == "legacy" else self.model.pred_proj

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if hasattr(destination, "_metadata"):
            destination._metadata[prefix[:-1]]["predictor_adaptation_mode"] = self.adaptation_mode
            destination._metadata[prefix[:-1]]["predictor_adaptation_location"] = (
                self.adaptation_location if self.adaptation_mode == "legacy" else None)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Different block namespaces also protect archived parameter-only loaders.
        # Metadata makes the architecture explicit without a required extra_state
        # key that would break strict loading of the old last-block state_dict.
        locations = [location for location in ("first", "last")
                     if any(key.startswith(prefix+f"adapted_{location}_block.") for key in state_dict)]
        entry = any(key.startswith(prefix+"entry_adapter.") for key in state_dict)
        inferred_mode = "low_rank_entry" if entry else ("legacy" if locations else "none")
        saved_mode = local_metadata.get("predictor_adaptation_mode", inferred_mode)
        if saved_mode == "joint_predictor" and not entry and not locations:
            inferred_mode = "joint_predictor"
        if (entry and locations) or saved_mode != inferred_mode or saved_mode != self.adaptation_mode:
            raise RuntimeError(
                f"Predictor adaptation mode mismatch: checkpoint={saved_mode!r}, host={self.adaptation_mode!r}")
        inferred = locations[0] if len(locations) == 1 else None
        saved = local_metadata.get("predictor_adaptation_location", inferred)
        expected = self.adaptation_location if self.adaptation_mode == "legacy" else None
        if len(locations) > 1 or saved != inferred or saved != expected:
            raise RuntimeError(f"Predictor adaptation location mismatch: checkpoint={saved!r}, host={expected!r}")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    @property
    def device(self) -> torch.device:
        return self.action_mean.device

    def train(self, mode: bool = True):
        """Keep dropout/BatchNorm deterministic; adapted weights still get gradients."""
        super().train(False)
        return self

    def adapted_parameters(self):
        """Declared consumer parameters; joint mode uses the original weights."""
        if self.adaptation_mode == "low_rank_entry":
            yield from self.entry_adapter.parameters()
        elif self.adaptation_mode == "legacy":
            yield from self.adapted_block.parameters()
            yield from self.adapted_pred_proj.parameters()
        elif self.adaptation_mode == "joint_predictor":
            yield from self.model.predictor.parameters()
            yield from self.model.pred_proj.parameters()

    @property
    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def preprocess_rgb(self, rgb: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Original evaluation order: RGB/255, ImageNet normalize, bilinear resize."""
        pixels = torch.as_tensor(rgb, device=self.device)
        if pixels.dtype != torch.uint8 or pixels.ndim != 4 or pixels.shape[-1] != 3:
            raise ValueError("Expected uint8 RGB [B,H,W,3]")
        pixels = pixels.permute(0, 3, 1, 2).float() / 255
        mean = pixels.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = pixels.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        return resize((pixels - mean) / std, self.image_size,
                      interpolation=InterpolationMode.BILINEAR, antialias=True)

    def encode_cls_and_patches(self, rgb: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return original final-layer normalized CLS and unpooled spatial tokens."""
        output = self.model.encoder(self.preprocess_rgb(rgb), interpolate_pos_encoding=True)
        return output.last_hidden_state[:, 0], output.last_hidden_state[:, 1:]

    def encode_rgb(self, rgb: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls, patches = self.encode_cls_and_patches(rgb)
        return self.model.projector(cls), patches

    def prepare_visual(self, rgb: np.ndarray | torch.Tensor) -> NativeVisualSource:
        """Cache an arrived image's final-block input and independent raw fact.

        This image-source preparation reads no activity state, goal, action or
        prediction request. A prospective activity preparation must already
        have been formed separately before the caller supplies this image.
        No source tensor is detached: later task credit can cross the actual
        native suffix and a caller's gain construction.
        """
        output = self.model.encoder(self.preprocess_rgb(rgb), interpolate_pos_encoding=True,
                                    output_hidden_states=True)
        cls = output.last_hidden_state[:, 0]
        return NativeVisualSource(output.hidden_states[-2], cls, self.model.projector(cls),
                                  output.last_hidden_state[:, 1:])

    @property
    def visual_positions(self) -> torch.Tensor:
        """The actual frozen visual patch positions, without the CLS position."""
        return self.model.encoder.embeddings.position_embeddings[:, 1:]

    def visual_key_value(self, source: NativeVisualSource) -> NativeVisualKeyValue:
        """W8 source coordinates; no final patch or CLS gain is substituted.

        Unlike ``read_visual``, this exposes the original patch K/V to queries
        generated by the persistent workspace. It does not change the native
        CLS attention or commit activity state.
        """
        if not isinstance(source, NativeVisualSource):
            raise TypeError("Expected this host's prepared native visual source")
        if source.tokens.shape[1:] != (257, self.patch_dim):
            raise ValueError("Expected native final-block input [B,257,192]")
        layer = self.model.encoder.encoder.layer[-1]
        attention = layer.attention.attention
        normalized = layer.layernorm_before(source.tokens)[:, 1:]
        def heads(projected):
            return projected.reshape(projected.shape[0], projected.shape[1],
                attention.num_attention_heads, attention.attention_head_size).transpose(1, 2)
        return NativeVisualKeyValue(
            heads(attention.key(normalized)), heads(attention.value(normalized)),
        )

    def read_visual(self, source: NativeVisualSource, gain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Receive one image through native CLS-to-patch key response gains.

        ``gain`` is [B,3,1,64]: three native visual heads, not the predictor's
        sixteen heads. It scales bias-free patch key responses in the CLS row;
        all original source tokens still compete in the full softmax. Other
        query rows are unchanged. Return (projected z_plus, normalized CLS).

        The native context plus an attention-mixture difference preserves
        zero-gain identity even when native attention uses fused SDPA. There
        is no value-dependent zero branch, so gain gradients exist at zero.
        Every original output projection, residual, MLP and norm is retained.
        This primitive neither defines nor updates a persistent activity state.
        """
        received, cls, _ = self._read_visual(source, gain)
        return received, cls

    def read_visual_with_moments(
        self, source: NativeVisualSource, gain: torch.Tensor,
        gain_basis: torch.Tensor, value_basis: torch.Tensor,
    ) -> tuple[torch.Tensor, NativeReadMoments]:
        """Receive and record moments from that very same native attention."""
        received, _, moments = self._read_visual(source, gain, (gain_basis, value_basis))
        return received, moments

    def _read_visual(self, source, gain, bases=None):
        if not isinstance(source, NativeVisualSource):
            raise TypeError("Expected this host's prepared native visual source")
        tokens = source.tokens
        layer = self.model.encoder.encoder.layer[-1]
        attention = layer.attention.attention
        heads, width = attention.num_attention_heads, attention.attention_head_size
        if tokens.ndim != 3 or tokens.shape[-1] != self.patch_dim or tokens.shape[1] < 2:
            raise ValueError("Expected complete final visual block tokens [B,N,192], N>=2")
        if gain.shape != (tokens.shape[0], heads, 1, width):
            raise ValueError(f"Expected visual key gain [B,{heads},1,{width}]")
        if gain.device != tokens.device or gain.dtype != tokens.dtype:
            raise ValueError("Visual source and gain must have the same device and dtype")
        if not bool(torch.isfinite(gain).all()):
            raise ValueError("Visual key gain must be finite")
        normalized = layer.layernorm_before(tokens)
        # Call the native attention kernel for the unmodified full context.
        native_context = attention(normalized)[0]
        query = attention.transpose_for_scores(attention.query(normalized[:, :1]))
        key = attention.transpose_for_scores(attention.key(normalized))
        value = attention.transpose_for_scores(attention.value(normalized))
        key_response = attention.transpose_for_scores(F.linear(normalized[:, 1:], attention.key.weight))
        logits = (query @ key.transpose(-1, -2)) / width**0.5
        change = (query @ (gain*key_response).transpose(-1, -2)) / width**0.5
        change = torch.cat((torch.zeros_like(change[..., :1]), change), dim=-1)
        weights = (logits+change).softmax(-1)
        weights_delta = weights-logits.softmax(-1)
        cls_delta = (weights_delta @ value).transpose(1, 2).reshape(tokens.shape[0], 1, -1)
        context = torch.cat((native_context[:, :1]+cls_delta, native_context[:, 1:]), dim=1)
        hidden = layer.attention.output(context, normalized) + tokens
        hidden = layer.output(layer.intermediate(layer.layernorm_after(hidden)), hidden)
        cls = self.model.encoder.layernorm(hidden)[:, 0]
        moments = None
        if bases is not None:
            moments = native_read_moments(weights, value, query, key_response, width**-0.5, *bases)
        return self.model.projector(cls), cls, moments

    def project_probe(self, pooled_patch: torch.Tensor) -> torch.Tensor:
        """Use the original CLS projector on a pooled native patch vector.

        This supplies a native coordinate map, not a claim that pooled patches
        have the CLS distribution. That evidence alignment requires training.
        """
        if pooled_patch.ndim < 2 or pooled_patch.shape[-1] != self.patch_dim:
            raise ValueError("Expected pooled native patch vectors [...,192]")
        shape = pooled_patch.shape
        return self.model.projector(pooled_patch.reshape(-1, self.patch_dim)).reshape(*shape[:-1], self.latent_dim)

    def project_visual_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Map each actual visual patch with the frozen native CLS projector.

        Fixed BatchNorm statistics make this a tokenwise map: another patch,
        candidate or future frame cannot change the current token's value.
        Sharing the projector defines the comparison coordinates; it does not
        establish that its patch outputs have the CLS training distribution.
        """
        if (patches.ndim != 3 or min(patches.shape[:2]) < 1
                or patches.shape[-1] != self.patch_dim
                or patches.device != self.device or not patches.is_floating_point()
                or not bool(torch.isfinite(patches).all())):
            raise ValueError("Expected finite actual visual patches [B,N,192]")
        projector = self.model.projector
        if any(parameter.requires_grad for parameter in projector.parameters()):
            raise RuntimeError("Visual comparison requires the frozen native projector")
        if any(module.training for module in projector.modules()
               if isinstance(module, nn.modules.batchnorm._BatchNorm)):
            raise RuntimeError("Visual projector BatchNorm statistics must remain fixed")
        parameter = next(projector.parameters(), None)
        if parameter is not None and patches.dtype != parameter.dtype:
            raise ValueError("Visual patches must share the native projector dtype")
        return self.project_probe(patches)

    def normalize_actions(self, native_relative: torch.Tensor) -> torch.Tensor:
        """Normalize per raw 2-D command before packing each five-command block."""
        commands = torch.as_tensor(native_relative, device=self.device, dtype=torch.float32)
        if commands.shape[-1] != 2:
            raise ValueError("Expected unnormalized native relative actions [...,2]")
        return (commands - self.action_mean) / self.action_std

    def action_embedding(self, packed: torch.Tensor) -> torch.Tensor:
        return self.model.action_encoder(packed)

    def advance_state(self, tokens: torch.Tensor, condition: torch.Tensor, *,
                      attention_mask: torch.Tensor) -> torch.Tensor:
        """SW1's actual native blocks, ending before the prediction readout.

        The caller supplies only the persistent rows and this event's arrived
        facts, already aligned to hidden coordinates. No old temporal position
        table, latent window, final norm, output projection or prediction head
        participates in this continuation. Boolean mask True means visible,
        as required by torch SDPA. Original three-frame calls remain causal.
        """
        if self.adaptation_mode not in ("none", "joint_predictor"):
            raise ValueError("Persistent native state requires the original shared predictor blocks")
        if (tokens.ndim != 3 or min(tokens.shape[:2]) < 1
                or tokens.shape[-1] != self.latent_dim):
            raise ValueError("Expected aligned native hidden rows [B,L,192]")
        if (condition.shape != tokens.shape or condition.device != tokens.device
                or condition.dtype != tokens.dtype):
            raise ValueError("Expected one native condition per legal hidden row")
        if (attention_mask.dtype != torch.bool or attention_mask.device != tokens.device
                or attention_mask.shape != (tokens.shape[1], tokens.shape[1])
                or not bool(attention_mask.any(-1).all())):
            raise ValueError("Expected a boolean event mask [L,L] with a visible source per row")
        transformer = self.model.predictor.transformer
        if not isinstance(transformer.input_proj, nn.Identity):
            raise ValueError("This SW host requires equal predictor input and hidden widths")
        hidden = self.model.predictor.dropout(tokens)
        native_condition = transformer.cond_proj(condition)
        for block in transformer.layers:
            hidden = block(hidden, native_condition, causal=False, attn_mask=attention_mask)
        return hidden

    def read_state(self, state: torch.Tensor) -> torch.Tensor:
        """SW3 readout of the last fixed state slot; never a recurrent input.

        Keep the original head's BatchNorm running statistics fixed even when
        its affine parameters learn. Future times/candidates must not supply
        batch statistics to an earlier readout.
        """
        if state.ndim != 3 or min(state.shape[:2]) < 1 or state.shape[-1] != self.latent_dim:
            raise ValueError("Expected persistent native hidden state [B,K,192]")
        if any(module.training for module in self.model.pred_proj.modules()
               if isinstance(module, nn.modules.batchnorm._BatchNorm)):
            raise RuntimeError("Native prediction-head BatchNorm statistics must remain fixed")
        transformer = self.model.predictor.transformer
        hidden = transformer.output_proj(transformer.norm(state[:, -1]))
        return self.model.pred_proj(hidden)

    def read_state_rows(self, state: torch.Tensor) -> torch.Tensor:
        """Apply the shared native prediction readout to every hidden row.

        This defines the latent boundary of the current recurrent operator.
        The historical hidden recurrence continues to use read_state directly.
        """
        if state.ndim != 3 or min(state.shape[:2]) < 1 or state.shape[-1] != self.latent_dim:
            raise ValueError("Expected native hidden rows [B,L,192]")
        batch, rows, width = state.shape
        return self.read_state(state.reshape(batch*rows, 1, width)).reshape(batch, rows, width)

    def predict_with_hidden(self, history: torch.Tensor, action_history: torch.Tensor, *,
                            reference: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the native mean and its same-forward terminal head input.

        The terminal hidden has passed all remaining native blocks, output
        normalization and output projection. It supplies NativeTotalMoment
        without introducing a trainable mean head or detaching input credit.
        The explicit reference still runs the original model.predict method.
        """
        if (history.ndim != 3 or history.shape[-1] != self.latent_dim
                or not 1 <= history.shape[1] <= self.history_length):
            raise ValueError("Expected latent history [B,T,192], 1<=T<=3")
        if action_history.shape != (*history.shape[:2], self.action_dim):
            raise ValueError("Expected normalized packed actions [B,T,10] aligned with history")
        actions = self.action_embedding(action_history)
        return self.predict_embedded_with_hidden(history, actions, reference=reference)

    def predict_embedded_with_hidden(self, history: torch.Tensor, actions: torch.Tensor, *,
                                     reference: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Original consumer with explicit W10 action-condition embeddings.

        The caller adds the state expression to the native action embedding.
        Packed controls remain a separate boundary in ``predict_with_hidden``.
        """
        if (history.ndim != 3 or history.shape[-1] != self.latent_dim
                or not 1 <= history.shape[1] <= self.history_length):
            raise ValueError("Expected latent history [B,T,192], 1<=T<=3")
        if actions.shape != history.shape or actions.dtype != history.dtype or actions.device != history.device:
            raise ValueError("Expected aligned native condition embeddings [B,T,192]")
        if reference and self.adaptation_mode == "joint_predictor":
            raise RuntimeError("Joint predictor learning has no immutable F0 reference")
        if reference or not self.adaptation_enabled or self.adaptation_mode == "joint_predictor":
            captured = {}
            def capture(module, inputs):
                captured["hidden"] = inputs[0].reshape(*history.shape[:2], self.latent_dim)[:, -1]
            handle = self.model.pred_proj.register_forward_pre_hook(capture)
            try:
                mean = self.model.predict(history, actions)[:, -1]
            finally:
                handle.remove()
            return mean, captured["hidden"]
        # Literal original ARPredictor/Transformer operations, replacing only
        # the declared native ConditionalBlock and the original pred_proj copy.
        predictor = self.model.predictor
        transformer = predictor.transformer
        hidden = predictor.dropout(history + predictor.pos_embedding[:, :history.shape[1]])
        hidden = transformer.input_proj(hidden)
        condition = transformer.cond_proj(actions)
        adapted_index = 0 if self.adaptation_location == "first" else len(transformer.layers)-1
        for index, block in enumerate(transformer.layers):
            selected = self.adapted_block if self.adaptation_mode == "legacy" and index == adapted_index else block
            hidden = selected(hidden, condition)
            if self.adaptation_mode == "low_rank_entry" and index == 0:
                hidden = self.entry_adapter(hidden)
        hidden = transformer.output_proj(transformer.norm(hidden))
        prediction = self.prediction_head(hidden.reshape(-1, self.latent_dim))
        return prediction.reshape(*history.shape[:2], self.latent_dim)[:, -1], hidden[:, -1]

    def predict_embedded(self, history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.predict_embedded_with_hidden(history, actions)[0]

    def predict(self, history: torch.Tensor, action_history: torch.Tensor, *, reference: bool = False) -> torch.Tensor:
        return self.predict_with_hidden(history, action_history, reference=reference)[0]

    def predict_reference(self, history: torch.Tensor, action_history: torch.Tensor) -> torch.Tensor:
        """Immutable native F0, including after the adapted consumer is trained."""
        return self.predict(history, action_history, reference=True)


def check_host(device: str = "cuda") -> dict:
    """Check exact native execution using actual official LeWM RGB and actions."""
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    host = LeWMHost(device)
    with np.load(NATIVE_PANEL, allow_pickle=False) as native:
        rgb = native["rgb"][:2, :3].copy()
        raw_actions = native["actions"][:2, :15].copy()
        np.testing.assert_array_equal(native["mean"], np.asarray(ACTION_MEAN, dtype=np.float32))
        np.testing.assert_array_equal(native["std"], np.asarray(ACTION_STD, dtype=np.float32))
    with torch.no_grad():
        images = rgb.reshape(-1, *rgb.shape[-3:])
        base, patches = host.encode_rgb(images)
        processed = host.preprocess_rgb(images).reshape(2, 3, 3, 224, 224)
        original = host.model.encode({"pixels": processed})["emb"]
        history = base.reshape(2, 3, host.latent_dim)
        packed = host.normalize_actions(torch.from_numpy(raw_actions)).reshape(2, 3, host.action_dim)
        native_next = host.model.predict(original, host.model.action_encoder(packed))[:, -1]
        adapter_next = host.predict(history, packed)
        torch.testing.assert_close(history, original, atol=0, rtol=0)
        torch.testing.assert_close(adapter_next, native_next, atol=0, rtol=0)
        torch.testing.assert_close(host.predict(history[:, :1], packed[:, :1]),
                                   host.model.predict(original[:, :1], host.model.action_encoder(packed[:, :1]))[:, -1],
                                   atol=0, rtol=0)
    latent_input = history.detach().clone().requires_grad_(True)
    action_input = packed.detach().clone().requires_grad_(True)
    next_z = host.predict(latent_input, action_input)
    latent_grad, action_grad = torch.autograd.grad(next_z.square().mean(), (latent_input, action_input))
    pooled = patches.detach().mean(1).requires_grad_(True)
    probe_grad, = torch.autograd.grad(host.project_probe(pooled).square().mean(), (pooled,))
    for grad in (latent_grad, action_grad, probe_grad):
        if not torch.isfinite(grad).all() or grad.norm() <= 0:
            raise ArithmeticError("Native frozen path lost finite nonzero input gradients")
    host.train(True)
    if any(module.training for module in host.modules()):
        raise ArithmeticError("Frozen original host entered train mode")
    if any(p.requires_grad or p.grad is not None for p in host.parameters()):
        raise ArithmeticError("Frozen original host acquired trainable weights or gradients")
    return {
        "status": "passed_native_equality_and_input_gradients",
        "source": str(AUTHOR_SOURCE), "checkpoint": str(CHECKPOINT), "config": str(CONFIG),
        "real_input_panel": str(NATIVE_PANEL), "episodes": [0, 1], "raw_frame_indices": [0, 5, 10],
        "device": str(host.device), "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(host.device) if host.device.type == "cuda" else None,
        "parameters": sum(p.numel() for p in host.parameters()), "all_parameters_frozen": True,
        "base_z_shape": list(history.shape), "patches_flat_batch_shape": list(patches.shape),
        "packed_actions_shape": list(packed.shape), "prediction_shape": list(next_z.shape),
        "native_encoder_max_abs_difference": float((history - original).abs().max()),
        "native_predictor_max_abs_difference": float((adapter_next - native_next).abs().max()),
        "latent_input_gradient_norm": float(latent_grad.norm()),
        "action_input_gradient_norm": float(action_grad.norm()), "probe_input_gradient_norm": float(probe_grad.norm()),
        "action_mean": list(ACTION_MEAN), "action_sample_std": list(ACTION_STD),
        "train_mode_remains_eval": True,
        "scope": "Native interface regression on two actual training prefixes; no training, simulator or benefit claim"
    }


def check_adaptation(device: str = "cuda") -> dict:
    """Real native inputs: exact initialization, trainable suffix, immutable F0."""
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    host = LeWMHost(device, adapt_predictor=True)
    with np.load(NATIVE_PANEL, allow_pickle=False) as native:
        rgb = native["rgb"][:2, :3].copy()
        raw = native["actions"][:2, :15].copy()
    with torch.no_grad():
        base, _ = host.encode_rgb(rgb.reshape(-1, 224, 224, 3))
        history = base.reshape(2, 3, host.latent_dim)
        actions = host.normalize_actions(torch.from_numpy(raw)).reshape(2, 3, host.action_dim)
        original = host.model.predict(history, host.model.action_encoder(actions))[:, -1]
        initial = host.predict(history, actions)
        reference = host.predict_reference(history, actions)
        torch.testing.assert_close(initial, original, atol=0, rtol=0)
        torch.testing.assert_close(reference, original, atol=0, rtol=0)
        torch.testing.assert_close(host.predict(history[:, :1], actions[:, :1]),
                                   host.predict_reference(history[:, :1], actions[:, :1]), atol=0, rtol=0)
    latent_input = history.detach().clone().requires_grad_(True)
    action_input = actions.detach().clone().requires_grad_(True)
    host.predict(latent_input, action_input).square().mean().backward()
    gradient_norms = {}
    gradient_counts = {}
    for name in ("adapted_last_block", "adapted_pred_proj"):
        parameters = list(getattr(host, name).parameters())
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in parameters):
            raise ArithmeticError(f"Missing/nonfinite adapted suffix gradient: {name}")
        gradient_norms[name] = float(sum(parameter.grad.square().sum() for parameter in parameters).sqrt())
        gradient_counts[name] = sum(bool(parameter.grad.norm() > 0) for parameter in parameters)
        if gradient_norms[name] <= 0:
            raise ArithmeticError(f"No adaptation gradient: {name}")
    for value in (latent_input.grad, action_input.grad):
        if value is None or not torch.isfinite(value).all() or value.norm() <= 0:
            raise ArithmeticError("Adapted path lost finite nonzero native input gradients")
    if any(parameter.requires_grad or parameter.grad is not None for parameter in host.model.parameters()):
        raise ArithmeticError("Original F0 became trainable or received gradients")
    original_pointers = {parameter.data_ptr() for parameter in host.model.parameters()}
    if any(parameter.data_ptr() in original_pointers for parameter in host.adapted_parameters()):
        raise ArithmeticError("Adapted suffix aliases immutable F0 parameters")
    # A reversible in-memory perturbation tests separation, not an optimizer step.
    with torch.no_grad():
        bias = host.adapted_pred_proj.net[-1].bias
        saved_bias = bias.detach().clone()
        bias.add_(0.01)
        altered = host.predict(history, actions)
        reference_after = host.predict(history, actions, reference=True)
        torch.testing.assert_close(reference_after, original, atol=0, rtol=0)
        if torch.equal(altered, original):
            raise ArithmeticError("Adapted suffix did not affect adapted predictions")
        adapted_shift = float((altered-original).abs().max())
        bias.copy_(saved_bias)
        torch.testing.assert_close(host.predict(history, actions), original, atol=0, rtol=0)
    host.train(True)
    if any(module.training for module in host.modules()):
        raise ArithmeticError("Native dropout/BatchNorm changed mode")
    return dict(status="passed_opt_in_native_suffix_adaptation_check", source=str(AUTHOR_SOURCE),
                checkpoint=str(CHECKPOINT), real_input_panel=str(NATIVE_PANEL),
                episodes=[0, 1], raw_frame_indices=[0, 5, 10],
                device=str(host.device), torch=torch.__version__,
                original_parameters=sum(parameter.numel() for parameter in host.model.parameters()),
                adapted_last_block_parameters=sum(parameter.numel() for parameter in host.adapted_last_block.parameters()),
                adapted_pred_proj_parameters=sum(parameter.numel() for parameter in host.adapted_pred_proj.parameters()),
                trainable_parameters=host.trainable_parameter_count,
                initial_adapted_F0_max_abs_difference=float((initial-original).abs().max()),
                initial_reference_F0_max_abs_difference=float((reference-original).abs().max()),
                reference_after_adapted_perturbation_max_abs_difference=float((reference_after-original).abs().max()),
                reversible_adapted_output_shift=adapted_shift,
                latent_input_gradient_norm=float(latent_input.grad.norm()),
                action_input_gradient_norm=float(action_input.grad.norm()),
                trainable_gradient_norms=gradient_norms,
                parameter_tensors_with_nonzero_gradient=gradient_counts,
                original_F0_frozen_and_unaliased=True, optimizer_steps=0,
                exact_identity_scope="initial adapted suffix and immutable reference; adapted no-probe is not promised F0 after optimization",
                mode="dropout and BatchNorm remain eval; copied suffix parameters are trainable")


def check_visual_receive(device: str = "cpu") -> dict:
    """Reproduce the visual receive metrics on two fixed native prefixes.

    This uses actual episodes 0/1 and frames 0/5/10, without training or an
    optimizer. The adapted consumer is the existing copied-suffix option.
    """
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    host = LeWMHost(device, adapt_predictor=True)
    with np.load(NATIVE_PANEL, allow_pickle=False) as native:
        rgb = native["rgb"][:2, :3].copy()
        raw_actions = native["actions"][:2, :15].copy()
    source = host.prepare_visual(rgb[:, -1])
    source_values = (source.tokens, source.cls, source.base, source.patches)
    saved_source = tuple(value.detach().clone() for value in source_values)
    gain = torch.zeros(2, 3, 1, 64, device=host.device, requires_grad=True)
    z_plus, cls_plus = host.read_visual(source, gain)
    torch.testing.assert_close(cls_plus, source.cls, atol=0, rtol=0)
    torch.testing.assert_close(z_plus, source.base, atol=0, rtol=0)
    previous, _ = host.encode_rgb(rgb[:, :2].reshape(-1, 224, 224, 3))
    history = torch.cat((previous.reshape(2, 2, host.latent_dim), z_plus[:, None]), dim=1)
    actions = host.normalize_actions(torch.from_numpy(raw_actions)).reshape(2, 3, host.action_dim)
    native_prediction = host.predict_reference(history, actions)
    native_gain_gradient, = torch.autograd.grad(native_prediction.square().mean(), gain, retain_graph=True)
    adapted_prediction = host.predict(history, actions)
    torch.testing.assert_close(adapted_prediction, native_prediction, atol=0, rtol=0)
    gradients = torch.autograd.grad(adapted_prediction.square().mean(), (gain, *host.adapted_parameters()))
    for gradient in (native_gain_gradient, *gradients):
        if not torch.isfinite(gradient).all():
            raise ArithmeticError("Visual receive produced a nonfinite gradient")
    if native_gain_gradient.norm() <= 0 or gradients[0].norm() <= 0:
        raise ArithmeticError("Zero visual gain lost native/adapted predictor credit")
    adapted_gradient_norm = sum(gradient.square().sum() for gradient in gradients[1:]).sqrt()
    if adapted_gradient_norm <= 0:
        raise ArithmeticError("Visual receive lost adapted consumer credit")
    layer = host.model.encoder.encoder.layer[-1]
    attention = layer.attention.attention
    with torch.no_grad():
        changed_z, changed_cls = host.read_visual(source, torch.full_like(gain, .1))
        if torch.equal(changed_z, source.base):
            raise ArithmeticError("Nonzero gain did not affect the projected CLS")
        # An independent fused-SDPA reference modifies keys directly instead
        # of reproducing read_visual's native-context difference expression.
        reference_gain = torch.linspace(-.2, .2, 3*64, device=host.device).reshape(1, 3, 1, 64).expand(2, -1, -1, -1)
        actual_z, actual_cls = host.read_visual(source, reference_gain)
        normalized = layer.layernorm_before(source.tokens)
        query, key, value = (attention.transpose_for_scores(projection(normalized))
                             for projection in (attention.query, attention.key, attention.value))
        modified_key = key.clone()
        response = attention.transpose_for_scores(F.linear(normalized[:, 1:], attention.key.weight))
        modified_key[:, :, 1:] += reference_gain*response
        cls_context = F.scaled_dot_product_attention(query[:, :, :1], modified_key, value)
        cls_context = cls_context.transpose(1, 2).reshape(2, 1, host.patch_dim)
        context = torch.cat((cls_context, attention(normalized)[0][:, 1:]), dim=1)
        hidden = layer.attention.output(context, normalized)+source.tokens
        hidden = layer.output(layer.intermediate(layer.layernorm_after(hidden)), hidden)
        expected_cls = host.model.encoder.layernorm(hidden)[:, 0]
        expected_z = host.model.projector(expected_cls)
        torch.testing.assert_close(actual_cls, expected_cls, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(actual_z, expected_z, atol=3e-6, rtol=3e-6)
    for saved, current in zip(saved_source, source_values):
        torch.testing.assert_close(saved, current, atol=0, rtol=0)
    if any(parameter.requires_grad or parameter.grad is not None for parameter in host.model.parameters()):
        raise ArithmeticError("Visual receive made original F0 trainable or accumulated its gradients")
    return dict(status="passed_native_visual_receive_contracts", device=str(host.device), torch=torch.__version__,
                data=str(NATIVE_PANEL), episodes=[0, 1], raw_frame_indices=[0, 5, 10],
                shapes=dict(final_block_input=list(source.tokens.shape), raw_cls=list(source.cls.shape),
                            raw_base=list(source.base.shape), raw_patches=list(source.patches.shape),
                            gain=list(gain.shape), z_plus=list(z_plus.shape), prediction=list(adapted_prediction.shape)),
                zero_gain_cls_max_abs_difference=float((cls_plus-source.cls).abs().max()),
                zero_gain_projected_max_abs_difference=float((z_plus-source.base).abs().max()),
                nonzero_gain_cls_max_abs_shift=float((changed_cls-source.cls).abs().max()),
                nonzero_gain_projected_max_abs_shift=float((changed_z-source.base).abs().max()),
                native_predictor_gain_gradient_norm=float(native_gain_gradient.norm()),
                zero_gain_end_to_end_gradient_norm=float(gradients[0].norm()),
                adapted_consumer_gradient_norm=float(adapted_gradient_norm),
                independent_nonzero_sdpa_cls_max_abs_difference=float((actual_cls-expected_cls).abs().max()),
                independent_nonzero_sdpa_projected_max_abs_difference=float((actual_z-expected_z).abs().max()),
                visual_heads=attention.num_attention_heads, visual_head_width=attention.attention_head_size,
                visual_block_parameters=sum(parameter.numel() for parameter in layer.parameters()),
                temporal_entry_block_parameters=sum(parameter.numel() for parameter in host.model.predictor.transformer.layers[0].parameters()),
                archived_adapted_last_block_parameters=sum(parameter.numel() for parameter in host.adapted_last_block.parameters()),
                archived_adapted_pred_proj_parameters=sum(parameter.numel() for parameter in host.adapted_pred_proj.parameters()),
                added_trainable_parameters=0, optimizer_steps=0, source_mutated=False,
                original_F0_frozen_without_parameter_gradients=True,
                attention_rule="Full original 257-source competition with bias-free patch key response gains; no patch-mass conservation",
                scope="Reusable visual primitive only; no persistent response state or learned receiver, no training or benefit claim")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--adaptation-check", action="store_true")
    checks.add_argument("--visual-receive-check", action="store_true")
    args = parser.parse_args()
    if args.visual_receive_check:
        result = check_visual_receive(args.device)
        output = HERE / "native_visual_receive_check.json"
    elif args.adaptation_check:
        result = check_adaptation(args.device)
        output = HERE / "host_adaptation_check.json"
    else:
        result = check_host(args.device)
        output = HERE / "host_check.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
