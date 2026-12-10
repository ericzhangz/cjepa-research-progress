"""Raw-step work with an unchanged, separately committed native LeWM context.

Only real block-end observations can supply an innovation. Candidate rollouts
clone the public context and work, then use the same recurrence without evidence.
The scalar terminal readout changes the goal potential of a native anchor.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .scoring import euclidean_values, path_cost

SCHEMA = "zero_drift_additive_potential"

if TYPE_CHECKING:
    from lewm_context import LatentContext


@dataclass(frozen=True)
class PreparedBlock:
    context: "LatentContext"
    work: Tensor
    action: Tensor
    raw_actions: Tensor
    goal: Tensor
    prior: Tensor


@dataclass(frozen=True)
class BlockState:
    context: "LatentContext"
    work: Tensor
    prior: Tensor
    observed: Tensor
    innovation: Tensor  # Factual innovation before any intervention weight.


@dataclass(frozen=True)
class PotentialForecast:
    physical: Tensor  # [B,C,K,D], unchanged native anchors
    work: Tensor      # [B,C,K,U], private work at each anchor
    cost: Tensor      # [B,C], geometric path and learned terminal potential


class SubconsciousJEPA(nn.Module):
    """One learned exponential raw-step recurrence and one terminal potential.

    A block has ``host.frameskip`` raw controls. Its first steps retain the last
    objective token; its last step uses the true observation when available,
    otherwise the frozen native prior. Work and goal cannot alter that prior or
    the objective commitment. Deployment parameters remain fixed.
    """

    def __init__(self, host: nn.Module, *, work_dim: int = 64,
                 hidden_dim: int = 64, history_encoder: bool = False):
        super().__init__()
        if min(work_dim, hidden_dim) < 1:
            raise ValueError("work_dim and hidden_dim must be positive")
        self.host = host.requires_grad_(False).eval()
        self.dim, self.work_dim = host.latent_dim, work_dim
        self.frameskip, self.action_dim = host.frameskip, host.action_dim
        if self.frameskip < 1 or self.action_dim % self.frameskip:
            raise ValueError("Native packed actions must contain equal-width raw controls")
        self.raw_action_dim = self.action_dim // self.frameskip
        reference = next(host.parameters(), None)
        if reference is None:
            reference = next(host.buffers(), None)
        factory = {} if reference is None else {"device": reference.device, "dtype": reference.dtype}
        rate_inputs = work_dim + self.raw_action_dim + 1
        candidate_inputs = work_dim + self.dim
        gate_inputs = 2 * self.dim
        self.history_encoder = None
        if history_encoder:
            # Match the trainable work budget with an active, nonrecurrent encoder.
            recurrent_parameters = work_dim * (rate_inputs + candidate_inputs + 1)
            recurrent_parameters += self.dim * (gate_inputs + 1)
            history_inputs = 4 * self.dim + 2 * self.action_dim
            history_width = max(1, round((recurrent_parameters - work_dim) /
                                         (history_inputs + work_dim + 1)))
            self.history_encoder = nn.Sequential(
                nn.Linear(history_inputs, history_width, **factory),
                nn.Tanh(), nn.Linear(history_width, work_dim, **factory), nn.Tanh(),
            )
        else:
            self.rate = nn.Linear(rate_inputs, work_dim, **factory)
            # A zero state with zero evidence cannot be driven by actions or bias.
            self.candidate = nn.Linear(candidate_inputs, work_dim, bias=False, **factory)
            self.goal_gate = nn.Linear(gate_inputs, self.dim, **factory)
        self.phi = nn.Sequential(
            nn.Linear(2 * self.dim + work_dim, hidden_dim, **factory),
            nn.Tanh(), nn.Linear(hidden_dim, 1, **factory),
        )
        nn.init.zeros_(self.phi[-1].weight)
        nn.init.zeros_(self.phi[-1].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.host.eval()
        return self

    def initial_work(self, reference: Tensor) -> Tensor:
        return reference.new_zeros((reference.shape[0], self.work_dim))

    def _check(self, anchor: Tensor, work: Tensor, goal: Tensor) -> None:
        if (anchor.ndim != 2 or anchor.shape[-1] != self.dim or goal.shape != anchor.shape
                or work.shape != (anchor.shape[0], self.work_dim)):
            raise ValueError("Expected anchor/goal [B,D] and work [B,U]")
        if any(value.device != anchor.device or value.dtype != anchor.dtype for value in (work, goal)):
            raise ValueError("Anchor, goal and work must share device and dtype")

    @staticmethod
    def _presence(reference: Tensor, present: Tensor | bool | None, available: bool) -> Tensor:
        if present is None:
            return torch.full((len(reference), 1), available, device=reference.device, dtype=torch.bool)
        mask = torch.as_tensor(present, device=reference.device)
        if mask.dtype != torch.bool:
            raise ValueError("Observation presence must be boolean")
        if mask.ndim == 0:
            mask = mask.expand(len(reference))
        if mask.shape == (len(reference),):
            mask = mask[:, None]
        if mask.shape != (len(reference), 1):
            raise ValueError("Observation presence must be scalar, [B], or [B,1]")
        if not available and bool(mask.any()):
            raise ValueError("A present observation requires actual evidence")
        return mask

    def step(self, work: Tensor, anchor: Tensor, action: Tensor, goal: Tensor,
             evidence: Tensor | None = None, present: Tensor | bool | None = None) -> Tensor:
        """Advance exactly one raw step; absent evidence is identically zero."""
        if self.history_encoder is not None:
            raise RuntimeError("Short-history work is reconstructed from a block context")
        self._check(anchor, work, goal)
        if action.shape != (len(anchor), self.raw_action_dim):
            raise ValueError("Expected one raw control per row")
        if action.device != anchor.device or action.dtype != anchor.dtype:
            raise ValueError("Raw controls must match the latent device and dtype")
        if evidence is not None and (evidence.shape != anchor.shape
                                    or evidence.device != anchor.device or evidence.dtype != anchor.dtype):
            raise ValueError("Evidence must match the raw latent anchor")
        mask = self._presence(anchor, present, evidence is not None)
        if evidence is None or not bool(mask.any()):
            innovation = torch.zeros_like(anchor)
        else:
            gate = self.goal_gate(torch.cat((anchor - goal, goal), -1)).sigmoid()
            innovation = torch.where(mask, evidence, 0) * gate
        rate = F.softplus(self.rate(torch.cat((work, action, mask.to(anchor.dtype)), -1)))
        candidate = self.candidate(torch.cat((work, innovation), -1)).tanh()
        retention = (-rate).exp()
        return retention * work + (1 - retention) * candidate

    def prepare(self, context: "LatentContext", work: Tensor, packed_action: Tensor,
                goal: Tensor, *, prior: Tensor | None = None) -> PreparedBlock:
        """Prepare the one frozen native block prediction before its outcome."""
        self._check(context.current, work, goal)
        if packed_action.shape != (len(goal), self.action_dim):
            raise ValueError("Expected one packed native action block [B,A]")
        if packed_action.device != goal.device or packed_action.dtype != goal.dtype:
            raise ValueError("Packed controls must match the latent device and dtype")
        snapshot = replace(context, states=context.states.clone(),
                           actions=None if context.actions is None else context.actions.clone())
        action = packed_action.clone()
        prediction = snapshot.prior(action, self.host.predict) if prior is None else prior.clone()
        if prediction.shape != goal.shape or prediction.device != goal.device or prediction.dtype != goal.dtype:
            raise ValueError("A supplied frozen prior must match [B,D], device and dtype")
        # Packed native controls are already normalized. Host.unpack_actions
        # returns physical environment units and must not enter the learned flow.
        raw = action.unflatten(-1, (self.frameskip, self.raw_action_dim))
        return PreparedBlock(snapshot, work.clone(), action, raw, goal.clone(), prediction)

    def receive(self, prepared: PreparedBlock, observed: Tensor | None = None,
                *, present: Tensor | bool | None = None,
                innovation_weight: float = 1.0) -> BlockState:
        """Execute raw work and commit the objective block-end fact separately."""
        prior = prepared.prior
        mask = self._presence(prior, present, observed is not None)
        if observed is not None and (observed.shape != prior.shape or observed.device != prior.device
                                     or observed.dtype != prior.dtype):
            raise ValueError("Real observations must match the frozen prior")
        factual = prior if observed is None else torch.where(mask, observed, prior)
        innovation = torch.zeros_like(prior) if observed is None else torch.where(mask, observed - prior, 0)
        committed = prepared.context.commit(prepared.action, factual)
        if self.history_encoder is not None:
            work = self.history_work(committed, None, prepared.goal)
            return BlockState(committed, work, prior, mask[:, 0], innovation)
        work = prepared.work
        for index, raw in enumerate(prepared.raw_actions.unbind(1)):
            last = index == self.frameskip - 1
            anchor = factual if last else prepared.context.current
            evidence = innovation * innovation_weight if last and observed is not None else None
            work = self.step(work, anchor, raw, prepared.goal, evidence, mask if last else None)
        return BlockState(committed, work, prior, mask[:, 0], innovation)

    def advance_block(self, context: "LatentContext", work: Tensor, packed_action: Tensor,
                      goal: Tensor, observed: Tensor | None = None,
                      present: Tensor | bool | None = None, prior: Tensor | None = None,
                      *, innovation_weight: float = 1.0) -> BlockState:
        return self.receive(self.prepare(context, work, packed_action, goal, prior=prior),
                            observed, present=present, innovation_weight=innovation_weight)

    def history_work(self, states, actions: Tensor | None, goal: Tensor) -> Tensor:
        """Encode the latest three objective facts independently at each request.

        An incomplete startup context repeats its earliest available fact and
        zero-pads nonexistent linking actions. No earlier work is read here.
        """
        if self.history_encoder is None:
            raise RuntimeError("Construct with history_encoder=True for the matched short-history control")
        if hasattr(states, "states"):
            if actions is not None:
                raise ValueError("Context already supplies its factual linking actions")
            actions, states = states.actions, states.states
        if states.ndim != 3 or states.shape[0] != len(goal) or states.shape[-1] != self.dim:
            raise ValueError("Expected factual states [B,T,D]")
        states = states[:, -3:]
        if not 1 <= states.shape[1] <= 3 or goal.shape != states[:, -1].shape:
            raise ValueError("Need at least one factual token and a matching goal")
        links = states.shape[1] - 1
        if actions is None:
            if links:
                raise ValueError("Multiple factual tokens require their linking actions")
            actions = states.new_zeros((len(states), 0, self.action_dim))
        if (actions.ndim != 3 or actions.shape[0] != len(states)
                or actions.shape[1] < links or actions.shape[-1] != self.action_dim):
            raise ValueError("Expected the factual linking packed actions [B,T-1,A]")
        actions = actions[:, -links:] if links else actions[:, :0]
        states = torch.cat((states[:, :1].expand(-1, 3 - states.shape[1], -1), states), 1)
        actions = torch.cat((actions.new_zeros((len(actions), 2 - links, self.action_dim)), actions), 1)
        return self.history_encoder(torch.cat((states.flatten(1), actions.flatten(1), goal), -1))

    def residual(self, anchor: Tensor, work: Tensor, goal: Tensor) -> Tensor:
        """Return the raw terminal residual centered at zero work [B]."""
        self._check(anchor, work, goal)
        difference = anchor - goal
        response = self.phi(torch.cat((difference, work, goal), -1))
        reference = self.phi(torch.cat((difference, torch.zeros_like(work), goal), -1))
        return (response - reference).squeeze(-1)

    def potential(self, anchor: Tensor, work: Tensor, goal: Tensor) -> Tensor:
        """Apply a nonnegative one-sided continuation to the additive residual."""
        residual = self.residual(anchor, work, goal)
        distance = euclidean_values(anchor, goal)
        zero = torch.zeros_like(residual)
        positive = torch.maximum(residual, zero)
        negative = torch.maximum(-residual, zero)
        denominator = distance + negative
        safe_denominator = torch.where(denominator == 0, 1, denominator)
        return positive + distance * (distance / safe_denominator)

    def forecast(self, context: "LatentContext", work: Tensor, branches: Tensor, goal: Tensor,
                 *, chunk_size: int | None = None, static: bool = False) -> PotentialForecast:
        """Score a private native path with only its terminal potential learned.

        Static scoring keeps work zero at every block, recovering the Euclidean
        path cost. A history encoder recomputes its work from each rolling context.
        """
        self._check(context.current, work, goal)
        if (branches.ndim != 4 or branches.shape[0] != len(goal)
                or min(branches.shape[1:3]) < 1 or branches.shape[-1] != self.action_dim):
            raise ValueError("Expected packed candidate branches [B,C,K,A]")
        batch, count, blocks, _ = branches.shape
        total = batch * count
        if chunk_size is None:
            chunk_size = total
        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        root = context.repeat_interleave(count)
        branch_actions = branches.reshape(total, blocks, self.action_dim)
        branch_work, branch_goal = work.repeat_interleave(count, 0), goal.repeat_interleave(count, 0)
        physical_chunks, work_chunks, cost_chunks = [], [], []
        for start in range(0, total, chunk_size):
            stop = min(total, start + chunk_size)
            private = replace(root, states=root.states[start:stop].clone(),
                              actions=None if root.actions is None else root.actions[start:stop].clone())
            objective = branch_goal[start:stop]
            working = self.initial_work(objective) if static else branch_work[start:stop].clone()
            anchors, working_states = [], []
            for action in branch_actions[start:stop].unbind(1):
                if static:
                    prior = private.prior(action, self.host.predict)
                    private = private.commit(action, prior)
                else:
                    result = self.advance_block(private, working, action, objective)
                    private, working = result.context, result.work
                anchors.append(private.current)
                working_states.append(working)
            anchors, working_states = torch.stack(anchors, 1), torch.stack(working_states, 1)
            values = euclidean_values(anchors, objective[:, None])
            terminal = self.potential(anchors[:, -1], working_states[:, -1], objective)
            physical_chunks.append(anchors)
            work_chunks.append(working_states)
            cost_chunks.append(path_cost(values, terminal=terminal))
        physical = torch.cat(physical_chunks).reshape(batch, count, blocks, self.dim)
        working = torch.cat(work_chunks).reshape(batch, count, blocks, self.work_dim)
        cost = torch.cat(cost_chunks).reshape(batch, count)
        return PotentialForecast(physical, working, cost)
