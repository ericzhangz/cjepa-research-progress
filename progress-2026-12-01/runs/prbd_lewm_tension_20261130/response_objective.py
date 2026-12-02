"""A fixed proper score for native physical moments and their task readout.

This is a learning utility, not another response-state operator. All targets
come from independent factual encodings. The score adds no parameters or
calibrated teacher requirement. The active total-moment coordinate uses the
same 193-parameter readout budget; the archived source experiment is unchanged.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class NativeTotalMoment(nn.Module):
    """Read the total factual second moment independently of native mean norm.

    ``initial_total_moment`` is a positive moment in the same normalized units
    as ``target.square().mean(-1)``. The active learner supplies its fit-only
    factual statistic explicitly; the default is only a positive API value.
    This estimates the same statistic as the historical residual-variance
    head, while removing its direct ``mean.square().mean(-1)`` dependence.
    Shared hidden-state gradients and the R16 task coupling remain intact.
    The output is positive, but finite estimates need not lie in the joint
    moment cone. ``moment_diagnostics`` reports that gap without clipping.
    """

    def __init__(self, dimension: int = 192, initial_total_moment: float = 1.0):
        super().__init__()
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise ValueError("Native total-moment dimension must be a positive integer")
        initial = float(initial_total_moment)
        if not math.isfinite(initial) or initial <= 0:
            raise ValueError("Initial total moment must be a finite positive scalar")
        self.affine = nn.Linear(dimension, 1)
        nn.init.zeros_(self.affine.weight)
        # Stable inverse softplus, including large positive initial moments.
        nn.init.constant_(self.affine.bias, initial+math.log(-math.expm1(-initial)))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.affine(hidden).squeeze(-1))


def moment_diagnostics(mean, norm_moment, goal):
    """Expose invalid finite moment estimates without changing the consumer.

    A negative signed variance gap violates ``m >= ||mean||²/D``. Such a
    pair can also predict a negative expected squared goal distance. These
    are diagnostics, not a clamp, fallback, extra loss, or calibration claim.
    """
    if mean.ndim < 1 or norm_moment.shape != mean.shape[:-1]:
        raise ValueError("Total norm moment must have the mean's leading shape")
    if goal.ndim < 1 or goal.shape[-1] != mean.shape[-1]:
        raise ValueError("Goal must have the same native dimension")
    if torch.broadcast_shapes(goal.shape, mean.shape) != mean.shape:
        raise ValueError("Goal must broadcast to the native mean shape")
    signed_gap = norm_moment-mean.square().mean(-1)
    cost = norm_moment-2*(goal*mean).mean(-1)+goal.square().mean(-1)
    return dict(signed_variance_gap=signed_gap, moment_cone_violation=signed_gap < 0,
                predicted_expected_cost=cost, negative_expected_cost=cost < 0)


def native_response_risk(mean, norm_moment, target, goal):
    """Return per-example losses; the caller owns episode/batch weighting.

    T=[Z/sqrt(D), ||Z||^2/D], w_g=[-2g/sqrt(D), 1]. The score is
    0.5*(T_hat-T)'(I+w_g*w_g')(T_hat-T), with no fitted loss weight.
    Positive definiteness identifies BOTH moments, unlike task-cost risk
    alone. This is a population conditional-risk property, not a guarantee
    about finite learning, prediction accuracy, or task-minimal compression.

    ``mean`` and ``target`` have equal [...,D] shape, ``norm_moment`` [...].
    The fixed goal may broadcast to the mean shape. The factual target and
    goal must have no trainable gradient path. No state or parameter is
    detached here; gradients into the prepared native path are preserved.
    """
    values = (mean, norm_moment, target, goal)
    if any(not isinstance(value, torch.Tensor) for value in values):
        raise TypeError("All native response inputs must be tensors")
    if mean.ndim < 1 or mean.shape[-1] < 1 or target.shape != mean.shape:
        raise ValueError("Mean and factual target must have equal [...,D] shape")
    if norm_moment.shape != mean.shape[:-1]:
        raise ValueError("Total norm moment must have the mean's leading shape")
    if goal.ndim < 1 or goal.shape[-1] != mean.shape[-1]:
        raise ValueError("Goal must have the same native dimension")
    if torch.broadcast_shapes(goal.shape, mean.shape) != mean.shape:
        raise ValueError("Goal must broadcast to the native mean shape")
    if any(not value.is_floating_point() or value.dtype != mean.dtype
           or value.device != mean.device for value in values):
        raise ValueError("Use the same floating dtype and device for all inputs")
    if target.requires_grad or goal.requires_grad:
        raise ValueError("Factual target and goal encodings must remain fixed")
    if any(not bool(torch.isfinite(value).all()) for value in values):
        raise ValueError("Native response inputs must be finite")
    mean_error = mean-target
    norm_error = norm_moment-target.square().mean(-1)
    task_error = norm_error-2*(goal*mean_error).mean(-1)
    latent = .5*mean_error.square().mean(-1)
    norm = .5*norm_error.square()
    task = .5*task_error.square()
    return dict(total=latent+norm+task, latent=latent, norm=norm, task=task,
                predicted_cost=norm_moment-2*(goal*mean).mean(-1)+goal.square().mean(-1),
                target_cost=(target-goal).square().mean(-1))
