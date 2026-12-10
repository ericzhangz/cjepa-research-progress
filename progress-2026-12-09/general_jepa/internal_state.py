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


def solve_supported_response(
    effects: Tensor,
    evidence: Tensor,
    consequence_jacobian: Tensor | None = None,
    *,
    capacity: int | None = None,
    noise_ratio: float | None = None,
) -> Tensor:
    """Solve a constrained response using only directions observed in the factual design.

    Effects has shape [receipts, latent, response]. The caller can remove
    nuisance directions from both effects and evidence before this solve.
    Consequence rows, when given, allocate capacity inside factual support.
    With a noise-to-prior variance ratio, allocate by explainable response variance.
    """
    if effects.ndim != 3 or evidence.shape != effects.shape[:-1] or not all(effects.shape):
        raise ValueError("Expected effects [receipts, latent, response] and matching evidence")
    if consequence_jacobian is not None:
        if (consequence_jacobian.ndim != 2 or not consequence_jacobian.shape[0]
                or consequence_jacobian.shape[1] != effects.shape[-1]):
            raise ValueError("Expected consequence derivatives [queries, response]")
        if capacity is None or capacity < 1:
            raise ValueError("Task-directed solving requires a positive capacity")
    elif capacity is not None:
        raise ValueError("Capacity is applied to supplied consequence derivatives")
    if noise_ratio is not None and not noise_ratio > 0:
        raise ValueError("Noise-to-prior variance ratio must be positive")

    design = effects.flatten(0, 1)
    left, scales, right = torch.linalg.svd(design, full_matrices=False)
    tolerance = torch.finfo(design.dtype).eps * max(design.shape) * scales[0]
    observed = scales > tolerance
    if not bool(observed.any()):
        return effects.new_zeros(effects.shape[-1])
    factual_scales = scales[observed]
    factual_basis = right[observed].T
    evidence_coordinates = left[:, observed].T @ evidence.flatten()
    if noise_ratio is None:
        whitened_basis = factual_basis / factual_scales
    else:
        inverse_scale = (factual_scales.square() + noise_ratio).rsqrt()
        whitened_basis = factual_basis * (factual_scales * inverse_scale)
        evidence_coordinates = evidence_coordinates * inverse_scale
    if consequence_jacobian is not None:
        evidence_coordinates = _retain_readout(
            whitened_basis, evidence_coordinates, consequence_jacobian, capacity
        )
    return whitened_basis @ evidence_coordinates


def _retain_readout(basis: Tensor, coordinates: Tensor, derivative: Tensor, capacity: int) -> Tensor:
    relevance = derivative @ basis
    _, strengths, directions = torch.linalg.svd(relevance, full_matrices=False)
    tolerance = torch.finfo(relevance.dtype).eps * max(relevance.shape) * strengths[0]
    selected = directions[:min(capacity, int((strengths > tolerance).sum()))]
    return selected.T @ (selected @ coordinates)


class NativeRevision(nn.Module):
    """Receive real innovations and condition the frozen predictor's private input."""

    def __init__(self, latent_dim: int, goal_dim: int, width: int = 32):
        super().__init__()
        if not 0 < goal_dim <= latent_dim or width < 1:
            raise ValueError("Expected positive dimensions and a goal within the native latent width")
        self.latent_dim = latent_dim
        self.goal_dim = goal_dim
        self.width = width
        self.evidence = nn.Linear(latent_dim, width, bias=False)
        self.goal_relation = nn.Linear(goal_dim, width, bias=False)
        self.gate = nn.Linear(3 * width, width)
        self.lift = nn.Linear(width, latent_dim, bias=False)
        nn.init.zeros_(self.lift.weight)

    def initial(self, reference: Tensor) -> Tensor:
        return reference.new_zeros(reference.shape[0], self.width)

    def input_revision(self, work: Tensor) -> Tensor:
        return self.lift(work)

    def receive(self, work: Tensor, predicted: Tensor, observed: Tensor, goal: Tensor) -> Tensor:
        if (predicted.shape != observed.shape or predicted.ndim != 2
                or work.shape != (predicted.shape[0], self.width)
                or goal.shape != (predicted.shape[0], self.goal_dim)):
            raise ValueError("Expected one aligned batch of predictions, real observations and goals")
        encoded = self.evidence(observed - predicted)
        relation = self.goal_relation(predicted[:, :self.goal_dim] - goal)
        gain = self.gate(torch.cat((work, relation, encoded), dim=-1)).sigmoid()
        proposal = encoded / (1 + encoded.abs())
        return work + gain * (proposal - proposal.abs() * work)

    def predict(self, context, action: Tensor, predict: Callable, work: Tensor) -> Tensor:
        return context.prior(action, predict, revision=self.input_revision(work))

    def rollout(self, context, actions: Tensor, predict: Callable, work: Tensor) -> Tensor:
        return context.rollout(actions, predict, revision=self.input_revision(work))


@dataclass(frozen=True)
class NativeResponseBelief:
    """One local native-response posterior, independent of planning goals."""

    mean: Tensor
    covariance: Tensor
    unobserved_covariance: Tensor

    @classmethod
    def nominal(cls, reference: Tensor, width: int, variance: float) -> "NativeResponseBelief":
        covariance = torch.eye(width, device=reference.device, dtype=torch.float64) * variance
        return cls(covariance.new_zeros(width), covariance, covariance)

    def observe_pair(
        self, effects: Tensor, residuals: Tensor, *, noise: float, diffusion: float
    ) -> "NativeResponseBelief":
        """Assimilate the difference of two non-overlapping observed transitions."""
        if (effects.ndim != 3 or effects.shape[0] != 2 or effects.shape[-1] != len(self.mean)
                or residuals.shape != effects.shape[:-1]):
            raise ValueError("Expected two causal response designs and their two factual residuals")
        if not (0 < noise < float("inf") and 0 <= diffusion < float("inf")):
            raise ValueError("Need finite positive measurement noise and nonnegative process diffusion")
        identity = torch.eye(len(self.mean), device=self.mean.device, dtype=self.mean.dtype)
        evolution = diffusion * identity
        predicted_covariance = self.covariance + evolution
        design = (effects[1] - effects[0]).to(self.mean)
        innovation = (residuals[1] - residuals[0]).to(self.mean) - design @ self.mean
        precision = torch.cholesky_inverse(torch.linalg.cholesky(predicted_covariance))
        precision = precision + design.T @ design / noise
        covariance = torch.cholesky_inverse(torch.linalg.cholesky(precision))
        mean = self.mean + covariance @ (design.T @ innovation / noise)
        return NativeResponseBelief(mean, covariance, self.unobserved_covariance + evolution)

    def read(self, derivative: Tensor | None = None, *, capacity: int | None = None) -> Tensor:
        """Read all directions, or retain a low-rank part of learnable response."""
        if capacity is None:
            if derivative is not None:
                raise ValueError("A derivative needs an explicit response capacity")
            return self.mean
        if capacity < 1 or (derivative is not None and
                            (derivative.ndim != 2 or derivative.shape[-1] != len(self.mean))):
            raise ValueError("Invalid response capacity or consequence derivative")
        learned = self.unobserved_covariance - self.covariance
        scales, directions = torch.linalg.eigh((learned + learned.T) * 0.5)
        tolerance = torch.finfo(scales.dtype).eps * len(scales) * self.unobserved_covariance.diag().max()
        observed = scales > tolerance
        if not bool(observed.any()):
            return torch.zeros_like(self.mean)
        basis = directions[:, observed]
        if derivative is None:
            basis = basis[:, -capacity:]
            return basis @ (basis.T @ self.mean)
        scale = scales[observed].sqrt()
        whitened = basis * scale
        coordinates = (basis.T @ self.mean) / scale
        return whitened @ _retain_readout(whitened, coordinates, derivative.to(self.mean), capacity)
