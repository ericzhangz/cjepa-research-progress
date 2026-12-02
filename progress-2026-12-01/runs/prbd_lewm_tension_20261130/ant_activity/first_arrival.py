"""One native pointwise head and a categorical first-arrival distribution.

Time0 is the real public root. Its sigmoid is P(already arrived); subsequent
sigmoids are conditional first-hit hazards, given no earlier arrival. No
candidate rollout is committed, and no future RGB/XY is an input to the head.
"""
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
import sys
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FirstArrivalDistribution:
    """All prefixes retained, with H future blocks and H+2 outcome classes.

    log_probs[...,0] is already arrived at the root; classes1..H are first
    future arrival in that block; classH+1 is no arrival through this horizon.
    log_survival[...,j] is log P(no arrival through root/future blockj).
    It includes the root's not-already-arrived probability. The planner should
    MINIMIZE terminal_survival, the original failure probability. Keeping the
    root factor in probability space attenuates candidate-action gradients
    when arrival is already likely. Log survival is retained for stable NLL
    and diagnostics; minimizing it has the same ordering but different GD.
    """
    logits: torch.Tensor
    log_probs: torch.Tensor
    log_survival: torch.Tensor

    @property
    def probabilities(self):
        return self.log_probs.exp()

    @property
    def cdf(self):
        return -torch.expm1(self.log_survival)

    @property
    def terminal_log_survival(self):
        return self.log_survival[..., -1]

    @property
    def terminal_survival(self):
        return self.terminal_log_survival.exp()

    def nll(self, labels, *, reduction="mean"):
        """Exact categorical NLL; observed-path categories never broadcast.

        labels must be integer Tensor with shape logits.shape[:-1]. For the
        head's [B,S,T] result this is [B,S], even when S=1. Unknown/missing
        trajectories are not the right-censored class: that class certifies
        observed absence of arrival through the requested endpoint.
        """
        if not isinstance(labels, torch.Tensor) or labels.dtype not in (torch.int32, torch.int64):
            raise TypeError("Categories must be an int32/int64 Tensor")
        if labels.shape != self.log_probs.shape[:-1]:
            raise ValueError("One category per observed path is required; no label broadcasting")
        if labels.device != self.log_probs.device:
            raise ValueError("Categories and distribution must share a device")
        if bool(((labels < 0) | (labels >= self.log_probs.shape[-1])).any()):
            raise ValueError("Category outside root/future/right-censored support")
        loss = -self.log_probs.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)
        if reduction == "none": return loss
        if reduction == "sum": return loss.sum()
        if reduction == "mean": return loss.mean()
        raise ValueError("reduction must be none, sum, or mean")


def first_arrival_distribution(logits, *, initial_activity=None):
    """Compose root plus conditional hazards without probability products.

    Low precision inputs accumulate logs in float32; float64 is preserved for
    numerical checks. No epsilon clamp, renormalizing softmax or truncation is
    used. Finite extreme logits therefore retain finite categorical NLLs.

    initial_activity optionally certifies the original raw0 boundary, where
    arrival is impossible because success counts only raw1..350. A bool or
    exactly batch-shaped bool Tensor then replaces only the root logit by
    -inf: root mass0, starting survival1, all future hazard logits unchanged.
    The impossible root category has NLL+inf; all legal categories remain
    stable and finite. Omitting the flag preserves the general-root model.
    """
    if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
        raise TypeError("Root/hazard logits must be a floating Tensor")
    if logits.ndim < 1 or logits.shape[-1] < 1:
        raise ValueError("At least the real-root logit is required")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Nonfinite root/hazard logits")
    value = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    if initial_activity is not None:
        if isinstance(initial_activity, bool):
            initial = torch.full(value.shape[:-1], initial_activity, device=value.device, dtype=torch.bool)
        elif (isinstance(initial_activity, torch.Tensor) and initial_activity.dtype == torch.bool
              and initial_activity.shape == value.shape[:-1] and initial_activity.device == value.device):
            initial = initial_activity
        else:
            raise ValueError("initial_activity must be bool or a same-device, exactly batch-shaped bool Tensor")
        root = torch.where(initial, torch.full_like(value[..., 0], -torch.inf), value[..., 0])
        value = torch.cat((root.unsqueeze(-1), value[..., 1:]), -1)
    log_hit = F.logsigmoid(value)
    log_not_hit = F.logsigmoid(-value)
    survival = log_not_hit.cumsum(-1)
    before = torch.cat((torch.zeros_like(survival[..., :1]), survival[..., :-1]), -1)
    arrivals = before + log_hit
    categories = torch.cat((arrivals, survival[..., -1:]), -1)
    return FirstArrivalDistribution(value, categories, survival)


class FirstArrivalHead(nn.Module):
    """Shared Linear(644,1), with no encoder or per-horizon heads.

    Feature coordinates:
      0:384 native fused state [visual256, proprio128];
      384:640 native goal RGB code256;
      640 original root remaining fraction (constant over the rollout);
      641 elapsed raw controls /350, i.e. j*5/350;
      642 negative SUM of native visual squared distance to the RGB goal;
      643 is_root (1 at real time0, 0 at all future blocks).

    The scalar visual interaction makes a linear head goal-pair dependent.
    is_root supplies an independent root/future intercept jump. The public
    linear.bias is the future baseline intercept; linear.weight[0,IS_ROOT]
    is the root-minus-future intercept. Training may initialize these from
    declared fit-only empirical logits, without any dev statistic. E.g. after
    zeroing weights, bias=hazard_logit and root-role weight=root_logit-
    hazard_logit give those two distinct priors. This module computes no prior
    from labels, and does not own the caller's parameter-freezing policy.
    At the known original raw0 boundary (remaining fraction exactly1), the
    learned root intercept is overridden by the task's exact zero-arrival
    probability; the first future block retains its own unchanged hazard.
    """
    ROOT_REMAINING = 640
    ELAPSED_FRACTION = 641
    NEGATIVE_VISUAL_DISTANCE = 642
    IS_ROOT = 643
    INPUT_DIM = 644
    RAW_BUDGET = 350
    ACTION_BLOCK = 5

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(self.INPUT_DIM, 1)

    def features(self, native_rollout, goal_visual, root_remaining_fraction):
        """[B,S,H+1,384], [B,256], [B] or [B,1] -> [B,S,H+1,644]."""
        if not isinstance(native_rollout, torch.Tensor) or not native_rollout.is_floating_point():
            raise TypeError("Native rollout must be a floating Tensor")
        if native_rollout.ndim != 4 or native_rollout.shape[-1] != 384 or min(native_rollout.shape[:3]) < 1:
            raise ValueError("Expected [B,S,H+1,384], including one real-root time slot")
        batch, samples, times, _ = native_rollout.shape
        if not isinstance(goal_visual, torch.Tensor) or goal_visual.shape != (batch, 256):
            raise ValueError("Expected native goal RGB code [B,256]")
        if goal_visual.device != native_rollout.device or goal_visual.dtype != native_rollout.dtype:
            raise ValueError("Goal and rollout must share floating dtype and device")
        if native_rollout.device != self.linear.weight.device:
            raise ValueError("Move the shared head to the native rollout device")
        if not bool(torch.isfinite(native_rollout).all() and torch.isfinite(goal_visual).all()):
            raise ValueError("Nonfinite native state or RGB goal")
        if not torch.equal(native_rollout[:, :, 0], native_rollout[:, :1, 0].expand(-1, samples, -1)):
            raise ValueError("Every candidate must start from the same real public root")
        remaining = torch.as_tensor(root_remaining_fraction, device=native_rollout.device, dtype=native_rollout.dtype)
        if remaining.shape == (batch, 1): remaining = remaining[:, 0]
        if remaining.shape != (batch,) or not bool(torch.isfinite(remaining).all()):
            raise ValueError("Expected finite root remaining fraction [B] or [B,1]")
        if bool(((remaining < 0) | (remaining > 1)).any()):
            raise ValueError("Root remaining fraction must lie in [0,1]")
        elapsed = torch.arange(times, device=native_rollout.device, dtype=native_rollout.dtype) * (5 / 350)
        tolerance = 4 * torch.finfo(native_rollout.dtype).eps
        if bool((elapsed[-1] > remaining + tolerance).any()):
            raise ValueError("Candidate horizon exceeds the original remaining350-control activity")
        goal = goal_visual[:, None, None].expand(-1, samples, times, -1)
        clock = remaining[:, None, None, None].expand(-1, samples, times, 1)
        elapsed = elapsed[None, None, :, None].expand(batch, samples, -1, -1)
        interaction = -(native_rollout[..., :256] - goal).square().sum(-1, keepdim=True)
        role = torch.zeros_like(elapsed)
        role[:, :, 0] = 1
        return torch.cat((native_rollout, goal, clock, elapsed, interaction, role), -1)

    def forward(self, native_rollout, goal_visual, root_remaining_fraction):
        features = self.features(native_rollout, goal_visual, root_remaining_fraction)
        logits = self.linear(features).squeeze(-1)
        # This is the known original-activity boundary, not an inferred class:
        # raw0 occupancy never counts as success. All candidates share it.
        initial = features[:, :, 0, self.ROOT_REMAINING] == 1
        return first_arrival_distribution(logits, initial_activity=initial)


@dataclass(frozen=True)
class FirstArrivalLabel:
    category: int
    kind: str
    first_hit_raw: Optional[int]
    root_raw: int
    endpoint_raw: int


def category_from_first_hit(first_hit_raw: int | None, *, root_raw: int,
                            horizon_blocks: int) -> FirstArrivalLabel:
    """One mapping from a verified original activity first hit to its category.

    first_hit_raw is an exact raw1..350 index, or None for observed absence.
    It must never mean an unknown/missing label. For official success[351],
    the caller verifies the dense record and finds the first True in1..350,
    excluding raw0. For an XY record use label_from_path below instead.
    Future classk covers raw(root+5(k-1)+1)..root+5k. The requested horizon
    only coarsens this same activity's tail; it does not restart its clock.
    """
    if isinstance(root_raw, bool) or not isinstance(root_raw, Integral) or root_raw < 0 or root_raw > 350 or root_raw % 5:
        raise ValueError("root_raw must be a native five-control boundary in [0,350]")
    if isinstance(horizon_blocks, bool) or not isinstance(horizon_blocks, Integral) or horizon_blocks < 0:
        raise ValueError("horizon_blocks must be a nonnegative integer")
    endpoint = int(root_raw + 5 * horizon_blocks)
    if endpoint > 350:
        raise ValueError("Horizon exceeds the original350-control deadline")
    if first_hit_raw is not None and (isinstance(first_hit_raw, bool) or not isinstance(first_hit_raw, Integral)
                                     or not 1 <= first_hit_raw <= 350):
        raise ValueError("first_hit_raw must be an exact original raw1..350 index, or verified no-hit None")
    first = None if first_hit_raw is None else int(first_hit_raw)
    if first is not None and first <= root_raw:
        category, kind = 0, "root"
    elif first is not None and first <= endpoint:
        category, kind = (first - int(root_raw) + 4) // 5, "future"
    else:
        category, kind = int(horizon_blocks) + 1, "right_censored"
    return FirstArrivalLabel(category, kind, first, int(root_raw), endpoint)


def label_from_path(raw_xy, goal_xy, *, root_raw, horizon_blocks):
    """Strict label from the actual original activity, never sampled RGB alone.

    Use the existing official radius<=1, first hit among raw1..350. A hit at
    raw0 is excluded. Dense observations throughout350 are required even for
    known early positives, so incomplete recordings are never selected by
    their observed outcome. category_from_first_hit is the sole bin mapping.
    """
    # Match the sibling experiments' one source of truth for actual task labels.
    parent = str(Path(__file__).resolve().parent.parent)
    if parent not in sys.path: sys.path.insert(0, parent)
    from activity_targets import ant_activity_outcome
    outcome = ant_activity_outcome(raw_xy, goal_xy, budget_raw=350, query_raw=root_raw)
    if not outcome.complete_budget_record:
        raise ValueError("Complete dense actual raw1..350 required; missing data is not right censoring")
    return category_from_first_hit(outcome.first_hit_raw_exact, root_raw=root_raw,
                                   horizon_blocks=horizon_blocks)
