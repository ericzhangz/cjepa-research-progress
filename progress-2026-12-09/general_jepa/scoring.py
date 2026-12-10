"""Read-only scoring around the actual goal; no new potential is constructed."""
import torch
from torch import Tensor, nn


PATH_WEIGHT = 0.2


def euclidean_values(predictions: Tensor, goal: Tensor) -> Tensor:
    return 0.5 * (predictions - goal).square().sum(-1)


def path_cost(values: Tensor, terminal: Tensor | None = None) -> Tensor:
    final = values[..., -1] if terminal is None else terminal
    return final + PATH_WEIGHT * values[..., :-1].sum(-1)


def _path_cost(potential, predictions, goal, work):
    if predictions.ndim < 2 or predictions.shape[-2] < 1:
        raise ValueError("predictions must contain at least one predicted step")
    values = potential(predictions, goal.unsqueeze(-2).expand_as(predictions),
                       work.unsqueeze(-2).expand_as(predictions))
    return path_cost(values)


def _check_inputs(predicted, goal, work):
    if predicted.shape != goal.shape or work.shape != predicted.shape:
        raise ValueError("predicted, true goal and u must have matching shapes")


def _check_values(value, predicted, goal):
    if not isinstance(value, Tensor) or value.shape != predicted.shape[:-1]:
        raise ValueError("potential must return one scalar per state")
    if value.device != predicted.device or value.dtype != predicted.dtype:
        raise ValueError("potential must preserve device and dtype")
    if not torch.isfinite(value).all():
        raise FloatingPointError("Nonfinite potential")
    if (value < 0).any():
        raise ValueError("Potential must be nonnegative at the evaluated samples")
    if (value[(predicted == goal).all(-1)] != 0).any():
        raise ValueError("Supplied scoring operations violate V(g, g, u) = 0")


class LowRankPotential(nn.Module):
    """Reuse supplied ``field.basis(z, g, u)`` without observation assimilation.

    This is the current recurrent geometry potential and
    path aggregation, including its existing 0.2 intermediate-step weight.
    No asymmetric term, coordinate shift or residual transform is introduced.
    """

    def __init__(self, field: nn.Module):
        super().__init__()
        self.field = field

    def potential(self, predicted: Tensor, goal: Tensor, work: Tensor) -> Tensor:
        _check_inputs(predicted, goal, work)
        difference = predicted - goal
        # Extensions receive private copies: candidate scoring cannot commit facts.
        basis = self.field.basis(predicted.clone(), goal.clone(), work.clone())
        if basis.shape[:-2] != predicted.shape[:-1] or basis.shape[-2] != predicted.shape[-1]:
            raise ValueError("basis must have shape [..., latent_dim, rank]")
        directional = basis.transpose(-2, -1) @ difference.unsqueeze(-1)
        value = 0.5 * (difference.square().sum(-1) + directional.square().sum((-2, -1)))
        _check_values(value, predicted, goal)
        return value

    def forward(self, predicted: Tensor, goal: Tensor, work: Tensor) -> Tensor:
        return self.potential(predicted, goal, work)

    def cost(self, predictions: Tensor, goal: Tensor, work: Tensor) -> Tensor:
        """Score private predicted paths while leaving the public u unchanged."""
        return _path_cost(self.potential, predictions, goal, work)


class CheckedPotential(nn.Module):
    """Consume a complete externally supplied ``V(z, g, u)`` unchanged.

    This is an interface for a supplied asymmetric potential, not an asymmetric
    construction. The implementation must already satisfy nonnegativity and
    V(g, g, u) = 0. Each call checks only its evaluated samples and corresponding
    true goals; these checks do not prove the properties over the whole domain.
    The implementation must be deterministic for fixed inputs.
    """

    def __init__(self, implementation: nn.Module):
        super().__init__()
        self.implementation = implementation

    def potential(self, predicted: Tensor, goal: Tensor, work: Tensor) -> Tensor:
        _check_inputs(predicted, goal, work)
        value = self.implementation(predicted.clone(), goal.clone(), work.clone())
        at_goal = self.implementation(goal.clone(), goal.clone(), work.clone())
        _check_values(value, predicted, goal)
        _check_values(at_goal, goal, goal)
        return value

    def forward(self, predicted: Tensor, goal: Tensor, work: Tensor) -> Tensor:
        return self.potential(predicted, goal, work)

    def cost(self, predictions: Tensor, goal: Tensor, work: Tensor) -> Tensor:
        return _path_cost(self.potential, predictions, goal, work)
