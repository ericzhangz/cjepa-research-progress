"""Two-receipt tension flow and two private consumers of one public work state."""

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .objective import commit_observation

if TYPE_CHECKING:
    from lewm_context import LatentContext


@dataclass(frozen=True)
class PreparedFeedback:
    """A causal snapshot with a factor of the read operator prepared before arrival."""

    context: "LatentContext"
    action: Tensor
    goal: Tensor
    prior: Tensor
    work_prior: Tensor
    basis: Tensor


@dataclass(frozen=True)
class FeedbackState:
    context: "LatentContext"
    work: Tensor
    observed: bool
    projected_innovation: Tensor | None


@dataclass(frozen=True)
class Forecast:
    physical: Tensor
    modulated: Tensor
    native_cost: Tensor
    modulated_cost: Tensor
    star_cost: Tensor
    offset: Tensor


def _path_cost(values: Tensor) -> Tensor:
    """Use the same terminal and intermediate weights for every consumer."""
    return values[..., -1] + 0.2 * values[..., :-1].sum(-1) / max(1, values.shape[-1] - 1)


def _soft_limit(value: Tensor, limit: float) -> Tensor:
    return value * torch.rsqrt(1 + (value / limit).square().sum(-1, keepdim=True))


class TensionJEPA(nn.Module):
    """Prepare a differentiable evidence basis and predict with a frozen host.

    Arm A limits the raw-latent offset of the last token of a private window.
    Arm B uses the unchanged physical rollout and a star-shaped potential.
    """

    def __init__(self, host: nn.Module, scale: Tensor, *, work_dim: int = 64,
                 rank: int = 4, hidden_dim: int = 64, correction_limit: float = 0.5,
                 kappa: float = 0.9, history_bottleneck: bool = False):
        super().__init__()
        dim = host.latent_dim
        if scale.shape != (dim,) or not scale.is_floating_point():
            raise ValueError("scale must be one floating-point value per physical latent coordinate")
        if not torch.isfinite(scale).all() or (scale < 1e-3).any():
            raise ValueError("scale must be finite and have the fitted 1e-3 lower bound")
        if not 1 <= rank <= dim or work_dim < 1 or hidden_dim < 1:
            raise ValueError("Invalid work dimension, hidden dimension or read rank")
        if not 0 < correction_limit < float("inf") or not 0 < kappa < 1:
            raise ValueError("correction_limit must be finite and positive, and kappa in (0, 1)")
        self.dim, self.work_dim, self.rank = dim, work_dim, rank
        self.correction_limit, self.kappa = correction_limit, kappa
        self.host = host.requires_grad_(False).eval()
        self.register_buffer("scale", scale.detach().clone())
        factory = {"device": scale.device, "dtype": scale.dtype}
        self.work_map = nn.Linear(work_dim, hidden_dim, bias=False, **factory)
        self.tension_map = nn.Linear(dim + 1, hidden_dim, bias=False, **factory)
        self.evidence_map = nn.Linear(dim, hidden_dim, bias=False, **factory)
        self.presence = nn.Parameter(scale.new_empty(hidden_dim))
        self.flow_bias = nn.Parameter(scale.new_zeros(hidden_dim))
        self.read_context = nn.Linear(2 * dim, 32, bias=False, **factory) if history_bottleneck else None
        self.raw_gamma = nn.Parameter(scale.new_tensor(math.log(math.expm1(0.15)))) if history_bottleneck else None
        context_dim = self.read_context.out_features if self.read_context is not None else 2 * dim
        self.read_hidden = nn.Linear(work_dim + context_dim, hidden_dim, **factory)
        self.read_out = nn.Linear(hidden_dim, dim * rank, **factory)
        self.lift = nn.Linear(work_dim, dim, bias=False, **factory)
        self.star_basis = nn.Linear(work_dim, dim * rank, bias=False, **factory)
        self.star_heading = nn.Linear(work_dim, dim, bias=False, **factory)
        for layer in (self.work_map, self.tension_map, self.evidence_map, self.read_hidden,
                      self.read_out, self.lift, self.star_basis, self.star_heading):
            nn.init.normal_(layer.weight, std=0.02)
        if self.read_context is not None:
            nn.init.normal_(self.read_context.weight, std=0.02)
        nn.init.zeros_(self.read_hidden.bias)
        # Start QR from a full-rank basis without suppressing gradients to the net.
        nn.init.orthogonal_(self.read_out.bias.view(dim, rank))
        nn.init.normal_(self.presence, std=0.02)

    def train(self, mode: bool = True):
        super().train(mode)
        self.host.eval()
        return self

    def initial_work(self, reference: Tensor) -> Tensor:
        return reference.new_zeros((reference.shape[0], self.work_dim))

    @property
    def damping(self) -> Tensor:
        if self.raw_gamma is None:
            return self.scale.new_ones(())
        return F.softplus(self.raw_gamma).clamp_min(torch.finfo(self.raw_gamma.dtype).tiny)

    def _check_work_and_goal(self, reference: Tensor, work: Tensor, goal: Tensor) -> None:
        if work.shape != (reference.shape[0], self.work_dim) or goal.shape != reference.shape:
            raise ValueError("Expected a work state [B,work_dim] and physical goal [B,latent_dim]")
        if any(t.device != reference.device or t.dtype != reference.dtype for t in (work, goal)):
            raise ValueError("Work and goal must match the physical device and dtype")

    def _step(self, work: Tensor, prior: Tensor, goal: Tensor, evidence: Tensor,
              observation_present: bool) -> Tensor:
        delta = (prior - goal) / self.scale
        magnitude = torch.linalg.vector_norm(delta, dim=-1, keepdim=True) / self.dim**0.5
        energy_input = (self.work_map(work) + self.tension_map(torch.cat((delta, magnitude), -1))
                        + self.evidence_map(evidence) + self.flow_bias)
        if observation_present:
            energy_input = energy_input + self.presence
        gamma = self.damping
        # The sigmoid derivative is at most 1/4. The Frobenius bound keeps the
        # step nonexpansive even as the learned damping changes.
        step_size = torch.reciprocal(gamma + 0.25 * self.work_map.weight.square().sum())
        gradient = gamma * work + energy_input.sigmoid() @ self.work_map.weight
        return work - step_size * gradient

    def prepare(self, context: "LatentContext", work: Tensor, action: Tensor,
                goal: Tensor, *, bounded_read: bool = False) -> PreparedFeedback:
        self._check_work_and_goal(context.current, work, goal)
        context = replace(context, states=context.states.clone(),
                          actions=None if context.actions is None else context.actions.clone())
        action = action.clone()
        goal = goal.clone()
        prior = context.prior(action, self.host.predict)
        work_prior = self._step(work, prior, goal, torch.zeros_like(prior), False)
        read_context = torch.cat((prior / self.scale, goal / self.scale), -1)
        if self.read_context is not None:
            read_context = self.read_context(read_context)
        args = torch.cat((work_prior, read_context), -1)
        directions = self.read_out(self.read_hidden(args).tanh()).reshape(-1, self.dim, self.rank)
        if bounded_read:
            # Factor A(I + Aᵀ A)^{-1}Aᵀ as BBᵀ before seeing the observation.
            identity = torch.eye(self.rank, dtype=directions.dtype, device=directions.device)
            lower = torch.linalg.cholesky(identity + directions.mT @ directions)
            basis = torch.linalg.solve_triangular(lower, directions.mT, upper=False).mT
            return PreparedFeedback(context, action, goal, prior, work_prior, basis)
        basis, triangular = torch.linalg.qr(directions, mode="reduced")
        diag = triangular.diagonal(dim1=-2, dim2=-1).abs()
        tolerance = torch.finfo(diag.dtype).eps * directions.abs().amax(dim=(-2, -1), keepdim=False)
        if not torch.isfinite(diag).all() or (diag <= tolerance[:, None]).any():
            raise FloatingPointError("The pre-observation read directions must have full column rank")
        return PreparedFeedback(context, action, goal, prior, work_prior, basis)

    def receive(self, prepared: PreparedFeedback, observed: Tensor | None,
                *, basis: Tensor | None = None, projected_innovation: Tensor | None = None) -> FeedbackState:
        """Commit the real observation and optionally intervene on its working read."""
        if projected_innovation is not None and (basis is not None or observed is None):
            raise ValueError("An innovation intervention requires an observation and a single read")
        if observed is None:
            return FeedbackState(prepared.context.commit(prepared.action, prepared.prior),
                                 prepared.work_prior, False, None)
        receipt = commit_observation(prepared.prior, observed)
        selected_basis = prepared.basis if basis is None else basis
        if (selected_basis.shape != prepared.basis.shape
                or selected_basis.device != prepared.basis.device or selected_basis.dtype != prepared.basis.dtype):
            raise ValueError("The counterfactual basis must match the prepared basis")
        if projected_innovation is None:
            innovation = receipt.residual / self.scale
            projected = (selected_basis @ (selected_basis.mT @ innovation.unsqueeze(-1))).squeeze(-1)
        else:
            projected = projected_innovation
            if (projected.shape != receipt.residual.shape or projected.device != receipt.residual.device
                    or projected.dtype != receipt.residual.dtype):
                raise ValueError("An innovation intervention must match the standardized observation residual")
        work = self._step(prepared.work_prior, prepared.prior, prepared.goal, projected, True)
        return FeedbackState(prepared.context.commit(prepared.action, receipt.observed),
                             work, True, projected)

    def star_potential(self, predicted: Tensor, goal: Tensor, work: Tensor) -> Tensor:
        """Return V in standardized latent coordinates for paths [B,C,H,D]."""
        difference = (predicted - goal[:, None, None]) / self.scale
        basis = self.star_basis(work).reshape(-1, self.dim, self.rank)
        heading = _soft_limit(self.star_heading(work), self.kappa)
        along_basis = torch.einsum("bdr,bchd->bchr", basis, difference)
        field = torch.einsum("bdr,bchr->bchd", basis, along_basis)
        radius = torch.linalg.vector_norm(difference, dim=-1, keepdim=True)
        transformed = difference + field + radius * heading[:, None, None]
        return 0.5 * transformed.square().sum(-1)

    def forecast(self, context: "LatentContext", work: Tensor, branches: Tensor, goal: Tensor) -> Forecast:
        self._check_work_and_goal(context.current, work, goal)
        if (branches.ndim != 4 or branches.shape[0] != context.current.shape[0]
                or min(branches.shape[1:3]) < 1 or branches.shape[-1] != self.host.action_dim):
            raise ValueError("Expected normalized candidate blocks [B,C,H,action_dim]")
        batch, count, horizon, action_dim = branches.shape
        actions = branches.reshape(batch * count, horizon, action_dim)
        root = context.repeat_interleave(count)
        physical = root.rollout(actions, self.host.predict).reshape(batch, count, horizon, self.dim)
        offset = _soft_limit(self.scale * self.lift(work), self.correction_limit)
        private_states = torch.cat((context.states[:, :-1], (context.current + offset)[:, None]), 1)
        private = replace(context, states=private_states).repeat_interleave(count)
        modulated = private.rollout(actions, self.host.predict).reshape(batch, count, horizon, self.dim)
        comparison_goal = goal[:, None, None]
        native_cost = _path_cost(((physical - comparison_goal) / self.scale).square().mean(-1))
        modulated_cost = _path_cost(((modulated - comparison_goal) / self.scale).square().mean(-1))
        star_cost = _path_cost(2 * self.star_potential(physical, goal, work) / self.dim)
        return Forecast(physical, modulated, native_cost, modulated_cost, star_cost, offset)
