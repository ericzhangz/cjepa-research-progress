"""Objectives from a finite menu of real continuations and observed latents."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def expected_activity_cost(scores: Tensor, truth_costs: Tensor, valid: Tensor, *, temperature: float) -> Tensor:
    """Return one expected real cost per root under the model's menu distribution.

    All three inputs have shape [B, C]. Lower planner costs receive higher
    probability. Only branches with a real outcome enter the distribution. The
    branch targets are constants in the gradient, so for each valid branch j,
    d E[c] / d scores[j] = p[j] * (E[c] - c[j]) / temperature.
    """
    if scores.ndim != 2 or not scores.numel() or truth_costs.shape != scores.shape or valid.shape != scores.shape:
        raise ValueError("Expected matching nonempty [B, C] planner costs, true costs and validity")
    if not scores.is_floating_point() or truth_costs.is_complex() or valid.dtype != torch.bool:
        raise ValueError("Expected floating planner costs, real true costs and boolean validity")
    if scores.device != truth_costs.device or scores.device != valid.device:
        raise ValueError("Planner costs, true costs and validity must share a device")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if bool((valid.sum(-1) < 2).any()):
        raise ValueError("Every root needs at least two branches with observed costs")
    if not bool(torch.isfinite(scores[valid]).all() and torch.isfinite(truth_costs[valid]).all()):
        raise ValueError("Observed branch costs and their planner scores must be finite")

    score_dtype = torch.promote_types(scores.dtype, torch.float32)
    planner = scores.to(score_dtype).masked_fill(~valid, torch.inf)
    centered = planner - planner.amin(-1, keepdim=True).detach()
    probabilities = torch.softmax(-centered / temperature, dim=-1)
    observed = truth_costs.detach().masked_fill(~valid, 0)
    return (probabilities * observed).sum(-1)


def visual_grounding_loss(predictions: Tensor, targets: Tensor, valid: Tensor) -> Tensor:
    """Return per-root mean squared error over genuinely observed vectors.

    Vectors have shape [B, C, D] or [B, C, T, D]. The boolean mask omits the
    latent dimension. Each root must have at least one observed vector. Targets
    are detached and padding contributes neither loss nor gradient.
    """
    if (predictions.ndim not in (3, 4) or not predictions.numel() or targets.shape != predictions.shape
            or valid.shape != predictions.shape[:-1]):
        raise ValueError("Expected matching [B, C, (T,) D] vectors and a leading-axis mask")
    if not predictions.is_floating_point() or not targets.is_floating_point() or valid.dtype != torch.bool:
        raise ValueError("Expected floating latent vectors and boolean validity")
    if predictions.device != targets.device or predictions.device != valid.device:
        raise ValueError("Predictions, targets and validity must share a device")
    counts = valid.flatten(1).sum(-1)
    if bool((counts == 0).any()):
        raise ValueError("Every root needs at least one observed latent vector")
    if not bool(torch.isfinite(predictions[valid]).all() and torch.isfinite(targets[valid]).all()):
        raise ValueError("Observed latent vectors and their predictions must be finite")

    padding = ~valid.unsqueeze(-1)
    dtype = torch.promote_types(torch.promote_types(predictions.dtype, targets.dtype), torch.float32)
    predicted = predictions.to(dtype).masked_fill(padding, 0)
    observed = targets.detach().to(dtype).masked_fill(padding, 0)
    squared_error = (predicted - observed).square().mean(-1)
    return squared_error.flatten(1).sum(-1) / counts
