"""Proposal initialization hook for an external CEM implementation."""
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class CEMInitialization:
    mean: Tensor
    scale: Tensor


def prepare_cem(mean: Tensor, scale: Tensor, work: Tensor,
                initializer: Callable | None = None) -> CEMInitialization:
    """Pass u to an optional supplied proposal initializer, then use its result.

    The caller constructs its ordinary initialization, including the remaining
    previous plan when applicable, and supplies the resulting mean/scale to
    its existing CEM. No solver, action selection, state transition or learned
    initialization is invented here. Missing initialization preserves the
    provided distribution exactly. The callback receives private copies.
    """
    if mean.shape != scale.shape or mean.device != scale.device or mean.dtype != scale.dtype:
        raise ValueError("CEM mean and scale must have matching shape, device and dtype")
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale < 0).any():
        raise ValueError("CEM initialization must be finite with nonnegative scale")
    initial = CEMInitialization(mean.clone(), scale.clone())
    if initializer is not None:
        initial = initializer(initial.mean, initial.scale, work.clone())
    if not isinstance(initial, CEMInitialization):
        raise TypeError("initializer must return CEMInitialization")
    for value in (initial.mean, initial.scale):
        if value.shape != mean.shape or value.device != mean.device or value.dtype != mean.dtype:
            raise ValueError("initializer must preserve the CEM distribution shape, device and dtype")
        if not torch.isfinite(value).all():
            raise FloatingPointError("Nonfinite supplied CEM initialization")
    if (initial.scale < 0).any():
        raise ValueError("CEM scale cannot be negative")
    return initial
