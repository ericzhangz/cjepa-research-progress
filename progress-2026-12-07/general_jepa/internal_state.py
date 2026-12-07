"""Explicit real-arrival and raw-step interfaces for a caller-owned state u."""
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn

from .objective import ObservationReceipt


@dataclass(frozen=True)
class InternalStepContext:
    """Available prediction and executed action, plus an optional real receipt.

    ``predicted`` is an internal prediction, never a newly committed fact.
    When a receipt exists, it must have been formed against this prediction.
    """

    predicted: Tensor
    executed_action: Tensor
    receipt: ObservationReceipt | None = None


class ObservationEMA(nn.Module):
    """Existing 0.8/0.2 receipt rule, using the now-unmodified ``s - p``.

    This is an observation-time baseline, not sustained internal computation.
    """

    def __init__(self, retention: float = 0.8):
        super().__init__()
        if not 0 <= retention <= 1:
            raise ValueError("retention must lie in [0, 1]")
        self.retention = retention

    def forward(self, work: Tensor, observed: Tensor, goal: Tensor, residual: Tensor) -> Tensor:
        return self.retention * work + (1 - self.retention) * residual


class InternalState(nn.Module):
    """Own update functions, while the activity owner holds the actual state.

    ``observation_update(u, s, g, s-p)`` is a separate real-arrival baseline.
    ``transition(u, context, g, obs_available)`` is an optional supplied unified
    operation, called both with and without a new observation. Its evolution
    formula, learning rule and usefulness are not defined here.
    Neither interface can return a replacement physical observation. Copies
    protect the caller's tensors from in-place updates without detaching them.
    """

    def __init__(self, observation_update: Callable | None = None, transition: Callable | None = None):
        super().__init__()
        self.observation_update = ObservationEMA() if observation_update is None else observation_update
        self.transition = transition

    @staticmethod
    def _validate(result: Tensor, work: Tensor) -> Tensor:
        if not isinstance(result, Tensor) or result.shape != work.shape:
            raise ValueError("state update must return a tensor matching u's shape")
        if result.device != work.device or result.dtype != work.dtype:
            raise ValueError("state update must preserve u's device and dtype")
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite internal state update")
        return result

    def receive(self, receipt: ObservationReceipt, goal: Tensor, work: Tensor) -> Tensor:
        """Run the separate arrival baseline, not the unified transition.

        Objective commitment stays ``receipt.observed``. Calling this baseline
        does not define or substitute for between-observation computation.
        """
        if work.shape != receipt.observed.shape or goal.shape != work.shape:
            raise ValueError("receipt, goal and u must have matching shapes")
        result = self.observation_update(work.clone(), receipt.observed,
                                         goal.clone(), receipt.residual)
        return self._validate(result, work)

    def step_internal_state(self, u_t: Tensor, context_t: InternalStepContext,
                            g: Tensor, obs_available: bool) -> Tensor:
        """Run a supplied transition on every raw step, without committing facts.

        Without a new observation the transition can read ``context.predicted``
        and the executed action. With one, it can also read the real ``s-p``.
        A missing transition always fails; the observation EMA is not selected
        implicitly. The caller alone decides when to commit a real receipt.
        """
        if not isinstance(obs_available, bool) or obs_available != (context_t.receipt is not None):
            raise ValueError("obs_available must agree with the presence of a real receipt")
        predicted = context_t.predicted
        if predicted.shape != u_t.shape or g.shape != u_t.shape:
            raise ValueError("prediction, goal and u must have matching shapes")
        receipt = context_t.receipt
        if receipt is not None:
            if (receipt.observed.shape != predicted.shape or receipt.residual.shape != predicted.shape
                    or not torch.equal(receipt.observed - predicted, receipt.residual)):
                raise ValueError("real receipt residual must match this step's prediction")
            receipt = ObservationReceipt(receipt.observed, receipt.residual)
        if self.transition is None:
            raise NotImplementedError("Supply transition to define unified internal-state computation")
        private_context = InternalStepContext(predicted.clone(), context_t.executed_action.clone(), receipt)
        result = self.transition(u_t.clone(), private_context, g.clone(), obs_available)
        return self._validate(result, u_t)
