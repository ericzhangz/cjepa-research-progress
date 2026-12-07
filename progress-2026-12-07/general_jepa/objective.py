"""Objective observation receipt; goals and internal state cannot alter it."""
import torch
from torch import Tensor


class ObservationReceipt:
    """Real encoding and residual snapshots with independent public reads.

    Construction and property reads copy tensors without detaching gradients.
    Mutating an input or a publicly returned tensor cannot rewrite the stored
    snapshots. This is a copying boundary, not a read-only Tensor type: Python
    still permits direct access to the conventionally private storage.
    The caller must provide a real, goal-independent observation encoding.
    """

    def __init__(self, observed: Tensor, residual: Tensor):
        self._observed = observed.clone()
        self._residual = residual.clone()

    @property
    def observed(self) -> Tensor:
        return self._observed.clone()

    @property
    def residual(self) -> Tensor:
        return self._residual.clone()


def commit_observation(prior: Tensor, observed: Tensor) -> ObservationReceipt:
    """Commit ``s`` unchanged and expose ``s - p`` to a separate state update."""
    if prior.shape != observed.shape or prior.device != observed.device or prior.dtype != observed.dtype:
        raise ValueError("prior and observed must have matching shape, device and dtype")
    if not torch.isfinite(prior).all() or not torch.isfinite(observed).all():
        raise FloatingPointError("Nonfinite prior or real observation")
    return ObservationReceipt(observed=observed, residual=observed - prior)
