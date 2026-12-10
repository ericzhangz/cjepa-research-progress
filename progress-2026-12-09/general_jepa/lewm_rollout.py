"""Frozen native LeWM rollouts for the offline unlabeled-contrast sampler.

The sampler supplies a single recorded latent, not a three-frame real prefix.
Rollout starts with that one token; later context tokens are private generated
predictions. The existing LatentContext manages the native rolling history.
Actions are already normalized and packed native blocks [B,H,10] for PushT
(five consecutive two-coordinate controls per block), as in PUSHT_COMPACT.pt.
No environment, image encoding, action renormalization, or labels are used.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from pathlib import Path
import sys

import torch
from torch import Tensor, nn


@lru_cache(maxsize=2)
def _native_module(name: str):
    """Reuse the current host/context source without copying their computation."""
    native_path = str(Path(__file__).resolve().parents[1] / "runs/prbd_lewm_tension_20261130")
    sys.path.insert(0, native_path)
    try:
        module = import_module(name)
    finally:
        sys.path.remove(native_path)
    return module


class FrozenLeWMRollout(nn.Module):
    """Adapter ``forward(s, perturbed_actions) -> [B,H,D]`` for the sampler.

    ``s`` contains exactly one real observation per row. This interface does
    not consume an earlier observed prefix. Generated predictions fill the
    native context only within this private rollout and are not real arrivals.
    """

    initial_context_frames = 1

    def __init__(self, host: nn.Module):
        super().__init__()
        # Keep loading the real model separate from construction so lightweight
        # native-host stubs can verify context alignment without vision imports.
        if (not isinstance(host, nn.Module) or not callable(getattr(host, "predict", None))
                or not all(hasattr(host, key) for key in
                           ("latent_dim", "action_dim", "history_length", "action_mean"))):
            raise TypeError("host must provide the native FrozenLeWM module interface")
        self.host = host
        self._require_frozen_host()
        self.eval()

    @classmethod
    def from_local_pusht(cls, device: str = "cpu") -> FrozenLeWMRollout:
        """Load the existing local PushT checkpoint through its native loader."""
        return cls(_native_module("gile_lewm").make_host("pusht", device))

    def train(self, mode: bool = True):
        if mode:
            raise ValueError("FrozenLeWMRollout is inference-only; training mode is forbidden")
        return super().train(False)

    def _require_frozen_host(self) -> None:
        if any(module.training for module in self.host.modules()):
            raise ValueError("The native FrozenLeWM and all submodules must be in eval mode")
        if any(parameter.requires_grad for parameter in self.host.parameters()):
            raise ValueError("All native FrozenLeWM parameters must remain frozen")

    @torch.no_grad()
    def forward(self, s: Tensor, perturbed_actions: Tensor) -> Tensor:
        self._require_frozen_host()
        if (s.ndim != 2 or s.shape[0] < 1 or s.shape[-1] != self.host.latent_dim
                or perturbed_actions.ndim != 3 or perturbed_actions.shape[0] != s.shape[0]
                or perturbed_actions.shape[1] < 1
                or perturbed_actions.shape[-1] != self.host.action_dim):
            raise ValueError("Expected s [B,D] and normalized native action blocks [B,H,A]")
        reference = self.host.action_mean
        if any(value.device != reference.device or value.dtype != reference.dtype
               for value in (s, perturbed_actions)):
            raise ValueError("States and packed actions must match the host device and dtype")
        if not torch.isfinite(s).all() or not torch.isfinite(perturbed_actions).all():
            raise ValueError("States and packed actions must be finite")
        LatentContext = _native_module("lewm_context").LatentContext
        context = LatentContext.start(s, history_size=self.host.history_length)
        result = context.rollout(perturbed_actions, self.host.predict)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Native LeWM rollout produced nonfinite predictions")
        return result
