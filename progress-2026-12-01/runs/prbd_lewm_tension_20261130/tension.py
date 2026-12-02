"""Causal activity preparation and factual advance for the native LeWM path.

The recent raw window remains the caller's independent factual context. The
activity state persists separately and influences visual reception only through
the gain formed before an image arrives. This parametric construction does not
claim the finite-model Q4 theorem or learned conditional-response semantics.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ActivityState:
    """Persistent activity coordinates, independent of the raw three-frame W."""

    value: torch.Tensor  # [B,192]


@dataclass(frozen=True)
class ActivityPreparation:
    """Pre-arrival visual gain and causal context reused by factual advance."""

    gain: torch.Tensor  # [B,3,1,64]
    context: torch.Tensor  # causal fields only, in the host's native coordinates


class ActivityReceiver(nn.Module):
    """One Prepare/Advance path; no query-time state read or imagined commit.

    Native coordinates are concatenated directly, without a learned scaling,
    normalization, gate, reset or projection. Prepare's final affine map is
    exactly zero initially. Advance uses ordinary PyTorch initialization and
    updates S additively after an actual received projected token z_plus.
    """

    width = 192
    def __init__(self, host_width=192, *, history_length=3, goal_width=None):
        super().__init__()
        if host_width not in (192, 384):
            raise ValueError("Expected native host width 192 (visual) or 384 (visual and proprio)")
        if history_length not in (1, 3):
            raise ValueError("Expected a native one- or three-frame predictor context")
        self.host_width = host_width
        self.goal_width = host_width if goal_width is None else goal_width
        if self.goal_width != host_width and (host_width, self.goal_width) != (384, 256):
            raise ValueError("Expected a native task goal or the Ant visual goal")
        self.history_length = history_length
        self.context_width = self.width + (history_length + 1) * host_width + self.goal_width + history_length + 1
        self.prepare_map = nn.Sequential(
            nn.Linear(self.context_width, self.width),
            nn.GELU(),
            nn.Linear(self.width, self.width),
        )
        self.advance_map = nn.Sequential(
            nn.Linear(self.context_width + host_width, self.width),
            nn.GELU(),
            nn.Linear(self.width, self.width),
        )
        nn.init.zeros_(self.prepare_map[-1].weight)
        nn.init.zeros_(self.prepare_map[-1].bias)

    def initial(self, batch, device=None, dtype=None):
        """A zero S before the first actual observation, independent of images."""
        if not isinstance(batch, int) or batch < 1:
            raise ValueError("Expected a positive batch size")
        parameter = self.prepare_map[0].weight
        return ActivityState(torch.zeros(
            batch, self.width,
            device=parameter.device if device is None else device,
            dtype=parameter.dtype if dtype is None else dtype,
        ))

    def _batch(self, state):
        if not isinstance(state, ActivityState):
            raise TypeError("Expected ActivityState")
        if state.value.ndim != 2 or state.value.shape[0] < 1 or state.value.shape[1] != self.width:
            raise ValueError("Expected activity state [B,192]")
        return state.value.shape[0]

    def prepare(self, state, raw_window, action_embedding, goal, remaining, *,
                condition_gain_on_state=True, condition_gain_on_goal=True,
                condition_advance_on_goal=True):
        """Form gain before the current image and before a prediction request.

        raw_window holds up to the native history length in chronological order.
        It is left padded; the accompanying validity mask distinguishes padding
        from an actual all-zero native token. action_embedding is the frozen
        native embedding of the actual executed action, not a candidate query.
        remaining is the activity's remaining fraction [B,1].
        condition_gain_on_state=False masks old S only in the gain input;
        prepared.context retains the real S for factual advance.
        Goal masks independently restrict the gain and factual advance inputs.
        A masked goal is a structural input restriction, not an observation.
        """
        if not isinstance(condition_gain_on_state, bool):
            raise TypeError("condition_gain_on_state must be bool")
        if not isinstance(condition_gain_on_goal, bool):
            raise TypeError("condition_gain_on_goal must be bool")
        if not isinstance(condition_advance_on_goal, bool):
            raise TypeError("condition_advance_on_goal must be bool")
        batch = self._batch(state)
        if (raw_window.ndim != 3 or raw_window.shape[0] != batch
                or raw_window.shape[2] != self.host_width
                or not 0 <= raw_window.shape[1] <= self.history_length):
            raise ValueError("Invalid raw_window shape for this native host")
        if action_embedding.shape != (batch, self.host_width):
            raise ValueError("Expected the executed action embedding in the native host width")
        if goal.shape != (batch, self.goal_width):
            raise ValueError("Expected the declared task goal in its native goal width")
        if remaining.shape != (batch, 1):
            raise ValueError("Expected remaining fraction [B,1]")
        fields = (raw_window, action_embedding, goal, remaining)
        if any(value.device != state.value.device or value.dtype != state.value.dtype for value in fields):
            raise ValueError("Activity context must share state dtype and device")
        length = raw_window.shape[1]
        padded = F.pad(raw_window, (0, 0, self.history_length - length, 0))
        mask = state.value.new_zeros(batch, self.history_length)
        if length:
            mask[:, -length:] = 1
        context = torch.cat((state.value, padded.flatten(1), mask,
                             action_embedding, goal, remaining), dim=1)
        gain_context = context
        if not condition_gain_on_goal or not condition_advance_on_goal:
            goal_start = self.context_width - self.goal_width - 1
            without_goal = torch.cat((context[:, :goal_start], torch.zeros_like(goal), remaining), dim=1)
            if not condition_gain_on_goal:
                gain_context = without_goal
            if not condition_advance_on_goal:
                context = without_goal
        if not condition_gain_on_state:
            gain_context = torch.cat((torch.zeros_like(state.value), gain_context[:, self.width:]), dim=1)
        gain = self.prepare_map(gain_context).reshape(batch, 3, 1, 64)
        return ActivityPreparation(gain, context)

    def advance(self, state, prepared, z_plus):
        """Commit one actual received z_plus; never call on an imagined output.

        Prepared context retains old S even when masked from gain formation.
        Its permitted causal fields are extended only by the actual received
        projected token. No detach truncates earlier factual advances.
        """
        batch = self._batch(state)
        if not isinstance(prepared, ActivityPreparation):
            raise TypeError("Expected ActivityPreparation")
        if prepared.context.shape != (batch, self.context_width):
            raise ValueError("Unexpected prepared context width")
        if z_plus.shape != (batch, self.host_width):
            raise ValueError("Expected actual received z_plus at the native host width")
        if (z_plus.device != state.value.device or z_plus.dtype != state.value.dtype
                or prepared.context.device != state.value.device
                or prepared.context.dtype != state.value.dtype):
            raise ValueError("Factual advance must share state dtype and device")
        delta = self.advance_map(torch.cat((prepared.context, z_plus), dim=1))
        return ActivityState(state.value + delta)

    def parameter_counts(self):
        return {
            "prepare": sum(parameter.numel() for parameter in self.prepare_map.parameters()),
            "advance": sum(parameter.numel() for parameter in self.advance_map.parameters()),
            "total": sum(parameter.numel() for parameter in self.parameters()),
        }
