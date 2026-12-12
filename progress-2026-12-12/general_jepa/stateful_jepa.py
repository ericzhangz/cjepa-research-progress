"""LeWM joint attention over a persistent token state and current evidence."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.down = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.up = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=5 ** 0.5)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + F.linear(F.linear(x, self.down), self.up)


class WorkAdaLN(nn.Sequential):
    """Keep the released block and its existing SiLU/LoRA parameter names."""

    def __init__(self, original: nn.Sequential):
        if len(original) != 2 or not isinstance(original[0], nn.SiLU) or not isinstance(original[1], LoRALinear):
            raise TypeError("Expected native SiLU followed by the adapted action projection")
        super().__init__(*original)
        rank, width = self[1].down.shape
        self.mix = nn.Parameter(self[1].down.new_zeros(rank, rank, width))

    def forward(self, condition):
        if not isinstance(condition, tuple):
            return super().forward(condition)
        action, work = condition
        x = self[0](action)
        linear = self[1]
        u = F.linear(x, linear.down)
        matrix = F.linear(work, self.mix.flatten(0, 1)).view(-1, *self.mix.shape[:2])
        # The same action condition is expanded to all rows of this native call.
        change = torch.bmm(matrix, u[:, :1].transpose(1, 2)).transpose(1, 2)
        return linear.base(x) + F.linear(u + change, linear.up)


class StatefulJEPA(nn.Module):
    """One state [B,K+1,D] with memory slots followed by measured/predicted sensors."""

    mechanism = "stateful_token"
    mix_scope = "static"

    def __init__(self, host: nn.Module, visual_dim: int, memory_tokens: int = 2, lora_rank: int = 4):
        super().__init__()
        if not 0 < visual_dim <= host.latent_dim or min(memory_tokens, lora_rank) < 1:
            raise ValueError("Invalid visual width, memory count or LoRA rank")
        if getattr(host, "entry_adapter", None) is not None or getattr(host, "adapter", None) is not None:
            raise ValueError("Initialize from the released predictor before installing LoRA")
        self.host = host.eval().requires_grad_(False)
        self.sensor_dim = host.latent_dim
        self.visual_dim = visual_dim
        self.memory_tokens = memory_tokens
        self.lora_rank = lora_rank
        self.action_dim = host.action_dim

        predictor = self.native
        if (not hasattr(predictor, "dropout") or predictor.pos_embedding.shape[-1] != self.sensor_dim
                or not len(predictor.transformer.layers)):
            raise ValueError("Expected the released AdaLN LeWM AR predictor")
        with torch.no_grad():
            action = predictor.pos_embedding.new_zeros(1, 1, self.action_dim)
            self.condition_dim = self.host.action_embedding(action).shape[-1]
        for block in predictor.transformer.layers:
            if not isinstance(block.attn.to_qkv, nn.Linear) or not isinstance(block.adaLN_modulation[-1], nn.Linear):
                raise ValueError("Expected unmodified native attention and AdaLN projections")
            block.attn.to_qkv = LoRALinear(block.attn.to_qkv, lora_rank)
            block.adaLN_modulation[-1] = LoRALinear(block.adaLN_modulation[-1], lora_rank)
        # Distinct slot offsets break identical-slot symmetry at first receipt.
        self.roles = nn.Parameter(predictor.pos_embedding.new_empty(memory_tokens + 3, self.sensor_dim))
        nn.init.normal_(self.roles, std=0.02)
        with torch.no_grad():
            self.roles[memory_tokens].zero_()  # Preserve the native current-token origin.

    @property
    def native(self) -> nn.Module:
        predictor = self.host.model.predictor
        return predictor.predictor if hasattr(predictor, "projector") else predictor

    def train(self, mode: bool = True):
        super().train(mode)
        self.host.eval()
        return self

    def initial(self, observed: Tensor) -> Tensor:
        if observed.ndim != 2 or observed.shape[-1] != self.sensor_dim:
            raise ValueError("Expected native sensors [B,D], including released proprioception")
        memory = observed.new_zeros(observed.shape[0], self.memory_tokens, self.sensor_dim)
        return torch.cat((memory, observed[:, None]), dim=1)

    def _check_state(self, state: Tensor, goal: Tensor) -> None:
        if (state.ndim != 3 or state.shape[1:] != (self.memory_tokens + 1, self.sensor_dim)
                or goal.shape != (state.shape[0], self.visual_dim)):
            raise ValueError("Expected state [B,K+1,D] and visual goal [B,V]")

    def _predict_tokens(self, tokens: Tensor, roles: Tensor, condition: Tensor) -> Tensor:
        predictor = self.native
        transformer = predictor.transformer
        tokens = predictor.dropout(tokens + predictor.pos_embedding[:, :1] + roles)
        hidden = transformer.input_proj(tokens)
        return self._project_sensor(self._run_blocks(hidden, condition))

    def _run_blocks(self, hidden: Tensor, condition: Tensor, *, private=False, initial=False) -> Tensor:
        transformer = self.native.transformer
        condition = transformer.cond_proj(condition).expand(-1, hidden.shape[1], -1)
        mix = (self.mix_scope == "shared" or (private and self.mix_scope != "static")
               or (initial and self.mix_scope == "initial_query"))
        for block in transformer.layers:
            inputs = (condition, block.norm1(hidden[:, :self.memory_tokens]).mean(1)) if mix else condition
            hidden = block(hidden, inputs, causal=False)
        return hidden

    def _project_sensor(self, hidden: Tensor) -> Tensor:
        transformer = self.native.transformer
        hidden = transformer.output_proj(transformer.norm(hidden))
        outer = self.host.model.predictor
        projection = outer.projector if hasattr(outer, "projector") else self.host.model.pred_proj
        return projection(hidden.flatten(0, 1)).reshape(*hidden.shape[:2], self.sensor_dim)

    def _goal_token(self, goal: Tensor) -> Tensor:
        # AntMaze goals are RGB only, while actual sensor tokens also carry proprioception.
        return F.pad(goal, (0, self.sensor_dim - self.visual_dim))[:, None]

    def unfold(self, state: Tensor, action: Tensor, goal: Tensor) -> Tensor:
        self._check_state(state, goal)
        if action.shape != (state.shape[0], self.action_dim):
            raise ValueError("Expected native packed action [B,A]")
        sequence = torch.cat((state, self._goal_token(goal)), dim=1)
        condition = self.host.action_embedding(action.contiguous()[:, None])
        return self._predict_tokens(sequence, self.roles[:-1], condition)[:, :-1]

    def assimilate(self, prior: Tensor, observed: Tensor, goal: Tensor) -> Tensor:
        self._check_state(prior, goal)
        if observed.shape != (prior.shape[0], self.sensor_dim):
            raise ValueError("Expected native measured sensors [B,D]")
        sequence = torch.cat((prior, self._goal_token(goal), observed[:, None]), dim=1)
        # Receipt uses the same blocks without a new action command.
        condition = prior.new_zeros(prior.shape[0], 1, self.condition_dim)
        tokens = self._predict_tokens(sequence, self.roles, condition)
        return torch.cat((tokens[:, :self.memory_tokens], observed[:, None]), dim=1)

    def advance_factual(self, state: Tensor, action: Tensor, goal: Tensor, observed: Tensor,
                        receipt_goal: Tensor) -> Tensor:
        prior = self.unfold(state, action, goal)
        return self.assimilate(prior, observed, receipt_goal)

    def rollout(self, root: Tensor, actions: Tensor, goal: Tensor, *, checkpoint_forecast: bool = False) -> Tensor:
        """Forecast native sensor vectors [B,C,H,D] in independent private states."""
        self._check_state(root, goal)
        if (actions.ndim != 4 or actions.shape[0] != root.shape[0] or actions.shape[-1] != self.action_dim
                or min(actions.shape[1:3]) < 1):
            raise ValueError("Expected normalized candidates [B,C,H,A]")
        batch, candidates, horizon, _ = actions.shape
        private = root.repeat_interleave(candidates, dim=0)
        repeated_goal = goal.repeat_interleave(candidates, dim=0)
        predictions = []
        for action in actions.flatten(0, 1).unbind(1):
            if checkpoint_forecast and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                private = checkpoint(self.unfold, private, action, repeated_goal, use_reentrant=False)
            else:
                private = self.unfold(private, action, repeated_goal)
            predictions.append(private[:, -1])
        return torch.stack(predictions, 1).reshape(batch, candidates, horizon, self.sensor_dim)


class JointPredictiveDynamics(StatefulJEPA):
    """Two synchronous Euler steps and one shared energy for prediction and receipt."""

    mechanism = "joint_predictive"

    def __init__(self, host: nn.Module, visual_dim: int, step_size: float = 0.05):
        if not math.isfinite(step_size) or step_size <= 0:
            raise ValueError("Expected a positive finite internal step size")
        super().__init__(host, visual_dim)
        self.step_size = step_size

    def physical(self, u: Tensor, anchor: Tensor, action: Tensor) -> Tensor:
        """Goal-free from the input roles through every layer of the native predictor."""
        tokens = torch.cat((u, anchor[:, None]), dim=1)
        condition = self.host.action_embedding(action.contiguous()[:, None])
        return self._predict_tokens(tokens, self.roles[:self.memory_tokens + 1], condition)[:, -1]

    def proposals(self, u: Tensor, anchor: Tensor, action: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
        tokens = torch.cat((u, anchor[:, None], self._goal_token(goal)), dim=1)
        condition = self.host.action_embedding(action.contiguous()[:, None])
        memory = self._predict_tokens(tokens, self.roles[:-1], condition)[:, :self.memory_tokens]
        return memory, self.physical(u, anchor, action)

    def _energy_step(
        self, u: Tensor, boundary: Tensor | None, anchor: Tensor, action: Tensor, goal: Tensor
    ) -> tuple[Tensor, Tensor]:
        differentiate = torch.is_grad_enabled()
        with torch.enable_grad():
            old = u if differentiate and u.requires_grad else u.detach().requires_grad_(True)
            memory, physical = self.proposals(old, anchor, action, goal)
            # Cotangents encode partial derivatives at fixed v, including when v starts at P(u).
            residual = old - memory
            if boundary is None:
                correction, = torch.autograd.grad(memory, old, residual, create_graph=differentiate)
                next_v = physical
            else:
                innovation = boundary - physical
                correction, = torch.autograd.grad((memory, physical), old, (residual, innovation),
                                                  create_graph=differentiate)
                next_v = boundary - self.step_size * innovation
            next_u = old + self.step_size * (correction - residual)
        if differentiate:
            return next_u, next_v
        return next_u.detach(), next_v.detach()

    def evidence_step(self, u: Tensor, anchor: Tensor, action: Tensor, residual: Tensor) -> Tensor:
        """Exact net evidence term for one clamped step, with the same frozen residual."""
        differentiate = torch.is_grad_enabled()
        with torch.enable_grad():
            old = u if differentiate and u.requires_grad else u.detach().requires_grad_(True)
            physical = self.physical(old, anchor, action)
            write, = torch.autograd.grad(physical, old, residual, create_graph=differentiate)
            delta = self.step_size * write
        return delta if differentiate else delta.detach()

    def prior(self, state: Tensor, action: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
        self._check_state(state, goal)
        if action.shape != (state.shape[0], self.action_dim):
            raise ValueError("Expected an issued or candidate packed action [B,A]")
        u, anchor = state[:, :-1], state[:, -1]
        u1, v1 = self._energy_step(u, None, anchor, action, goal)
        return self._energy_step(u1, v1, anchor, action, goal)

    def unfold(self, state: Tensor, action: Tensor, goal: Tensor) -> Tensor:
        u, v = self.prior(state, action, goal)
        return torch.cat((u, v[:, None]), dim=1)

    def clamped_step(self, u: Tensor, v: Tensor, anchor: Tensor, action: Tensor, goal: Tensor) -> Tensor:
        return self._energy_step(u, v, anchor, action, goal)[0]

    def receive(self, u_minus: Tensor, v_minus: Tensor, anchor: Tensor, action: Tensor,
                goal: Tensor, observed: Tensor) -> Tensor:
        if observed.shape != v_minus.shape or observed.shape != anchor.shape:
            raise ValueError("Expected this transition's measured terminal sensor vector")
        u = self.clamped_step(u_minus, observed, anchor, action, goal)
        u = self.clamped_step(u, observed, anchor, action, goal)
        return torch.cat((u, observed[:, None]), dim=1)

    def assimilate(self, prior: Tensor, observed: Tensor, goal: Tensor, *, anchor: Tensor, action: Tensor) -> Tensor:
        return self.receive(prior[:, :-1], prior[:, -1], anchor, action, goal, observed)

    def advance_factual(self, state: Tensor, action: Tensor, goal: Tensor, observed: Tensor,
                        receipt_goal: Tensor) -> Tensor:
        u, v = self.prior(state, action, goal)
        return self.receive(u, v, state[:, -1], action, receipt_goal, observed)

    def assimilation_arms(self, u_minus: Tensor, v_minus: Tensor, anchor: Tensor, action: Tensor,
                          goal: Tensor, observed: Tensor) -> dict[str, Tensor]:
        residual = observed - v_minus
        no_first = self.clamped_step(u_minus, v_minus, anchor, action, goal)
        initial_write = self.evidence_step(u_minus, anchor, action, residual)
        first = no_first + initial_write
        background = self.clamped_step(first, v_minus, anchor, action, goal)
        second_write = self.evidence_step(first, anchor, action, residual)
        no_evidence_read = self.evidence_step(no_first, anchor, action, residual)
        arms = {
            "A": u_minus,
            "N": self.clamped_step(no_first, v_minus, anchor, action, goal),
            "B": background,
            "C": background + second_write,
            "D": background + initial_write,
            "D_star": background + no_evidence_read,
        }
        return {name: torch.cat((u, observed[:, None]), dim=1) for name, u in arms.items()}


@dataclass(frozen=True)
class HiddenState:
    hidden: Tensor
    anchor: Tensor


@dataclass(frozen=True)
class PendingTransition:
    hidden: Tensor
    prediction: Tensor
    anchor: Tensor
    condition: Tensor
    goal: Tensor


class HiddenContinuationJEPA(StatefulJEPA):
    """Native hidden work, a goal-free physical proposal, and real fact submission."""

    def __init__(self, host: nn.Module, visual_dim: int, memory_tokens: int = 2, lora_rank: int = 4,
                 mechanism: str = "incremental"):
        if mechanism not in {"incremental", "joint", "recurrent"}:
            raise ValueError("Expected incremental, joint or recurrent continuation")
        super().__init__(host, visual_dim, memory_tokens, lora_rank)
        self.mechanism = mechanism
        self.hidden_dim = self.native.transformer.norm.normalized_shape[-1]
        self.roles = nn.Parameter(self.roles.new_empty(memory_tokens + 1, self.hidden_dim))
        nn.init.normal_(self.roles, std=0.02)
        self.step_size = 0.05

    def initial(self, observed: Tensor) -> HiddenState:
        if observed.ndim != 2 or observed.shape[-1] != self.sensor_dim:
            raise ValueError("Expected full native sensors [B,D]")
        hidden = self.roles[:self.memory_tokens].expand(observed.shape[0], -1, -1)
        return HiddenState(hidden, observed)

    def _embed_sensors(self, sensors: Tensor) -> Tensor:
        native = self.native
        return native.transformer.input_proj(native.dropout(sensors + native.pos_embedding[:, :1]))

    def _hidden_proposal(self, hidden: Tensor, anchor: Tensor, condition: Tensor, goal: Tensor) -> Tensor:
        sensors = self._embed_sensors(torch.stack((anchor, goal), dim=1))
        sensors = torch.cat((sensors[:, :1], sensors[:, 1:] + self.roles[-1]), dim=1)
        return self._run_blocks(torch.cat((hidden, sensors), dim=1), condition)[:, :self.memory_tokens]

    def _physical(self, hidden: Tensor, anchor: Tensor, condition: Tensor, *, private=False) -> Tensor:
        # The input sequence has no goal token, including at the first block.
        inputs = torch.cat((hidden, self._embed_sensors(anchor[:, None])), dim=1)
        return self._project_sensor(self._run_blocks(inputs, condition, private=private)[:, -1:])[:, 0]

    def physical(self, hidden: Tensor, anchor: Tensor, action: Tensor) -> Tensor:
        return self._physical(hidden, anchor, self.host.action_embedding(action.contiguous()[:, None]))

    def _prepare(self, state: HiddenState, action: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
        batch = state.anchor.shape[0]
        if (state.hidden.shape != (batch, self.memory_tokens, self.hidden_dim)
                or state.anchor.shape != (batch, self.sensor_dim) or goal.shape != state.anchor.shape
                or action.shape != (batch, self.action_dim)):
            raise ValueError("Expected hidden slots, full native anchor and goal, and one packed action")
        condition = self.host.action_embedding(action.contiguous()[:, None])
        if self.mechanism != "joint":
            return self._hidden_proposal(state.hidden, state.anchor, condition, goal), condition
        # The control shares width, tokens and proposal/readout budget. Its free
        # step starts at zero physical residual and follows the square energy.
        track = torch.is_grad_enabled()
        with torch.enable_grad():
            old = state.hidden if track and state.hidden.requires_grad else state.hidden.detach().requires_grad_(True)
            proposal = self._hidden_proposal(old, state.anchor, condition, goal)
            residual = old - proposal
            pullback, = torch.autograd.grad(proposal, old, residual, create_graph=track)
            prepared = old + self.step_size * (pullback - residual)
        return prepared if track else prepared.detach(), condition

    def prior(self, state: HiddenState, action: Tensor, goal: Tensor) -> PendingTransition:
        hidden, condition = self._prepare(state, action, goal)
        # Keep the graph of the issued physical readout even during factual
        # inference. Receipt needs its derivative, not another forward pass.
        with torch.enable_grad():
            if not hidden.requires_grad:
                hidden = hidden.detach().requires_grad_(True)
            prediction = self._physical(hidden, state.anchor, condition)
        return PendingTransition(hidden, prediction, state.anchor, condition, goal)

    def observation_jacobian(self, pending: PendingTransition) -> Tensor:
        """Differentiate the issued readout [B,D] in its cached hidden coordinates."""
        prediction = pending.prediction
        basis = torch.eye(self.sensor_dim, device=prediction.device, dtype=prediction.dtype)
        rows = []
        track = torch.is_grad_enabled()
        # Chunk exact rows to bound the native attention backward workspace.
        for block in basis.split(16):
            derivative, = torch.autograd.grad(
                prediction, pending.hidden, block[:, None].expand(-1, len(prediction), -1),
                is_grads_batched=True, create_graph=track, retain_graph=True,
            )
            rows.append(derivative.flatten(2).transpose(0, 1))
        return torch.cat(rows, dim=1)

    @staticmethod
    def fact_displacement(jacobian: Tensor, innovation: Tensor) -> Tensor:
        """Solve (I + GGᵀ) w = e and return Gᵀw for the fixed K=W=I contract."""
        transpose = jacobian.transpose(-1, -2)
        identity = torch.eye(jacobian.shape[-2], device=jacobian.device, dtype=jacobian.dtype)
        dual = torch.linalg.solve(jacobian @ transpose + identity, innovation[..., None])
        return (transpose @ dual).squeeze(-1)

    def receive(self, pending: PendingTransition, observed: Tensor) -> HiddenState:
        if observed.shape != pending.prediction.shape:
            raise ValueError("Expected the measured terminal sensors of the issued transition")
        track = torch.is_grad_enabled()
        if self.mechanism == "recurrent":
            return HiddenState(pending.hidden if track else pending.hidden.detach(), observed)
        innovation = observed - pending.prediction
        if self.mechanism == "incremental":
            jacobian = self.observation_jacobian(pending)
            displacement = self.fact_displacement(jacobian, innovation).reshape_as(pending.hidden)
        else:
            with torch.enable_grad():
                proposal = self._hidden_proposal(pending.hidden, pending.anchor, pending.condition, pending.goal)
                residual = pending.hidden - proposal
                pullback, = torch.autograd.grad(
                    (proposal, pending.prediction), pending.hidden, (residual, innovation), create_graph=track,
                )
                displacement = self.step_size * (pullback - residual)
        updated = pending.hidden + displacement
        return HiddenState(updated if track else updated.detach(), observed)

    def _private_block(self, hidden: Tensor, anchor: Tensor, action: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
        hidden, condition = self._prepare(HiddenState(hidden, anchor), action, goal)
        return hidden, self._physical(hidden, anchor, condition)

    def rollout(self, root: HiddenState, actions: Tensor, goal: Tensor, *,
                checkpoint_forecast: bool = False) -> Tensor:
        if (actions.ndim != 4 or actions.shape[0] != len(root.anchor) or actions.shape[-1] != self.action_dim
                or min(actions.shape[1:3]) < 1):
            raise ValueError("Expected candidates [B,C,H,A]")
        batch, candidates, horizon, _ = actions.shape
        hidden = root.hidden.repeat_interleave(candidates, dim=0)
        anchor = root.anchor.repeat_interleave(candidates, dim=0)
        goals = goal.repeat_interleave(candidates, dim=0)
        predictions = []
        step = self._private_block
        if checkpoint_forecast and torch.is_grad_enabled():
            from functools import partial
            from torch.utils.checkpoint import checkpoint

            step = partial(checkpoint, step, use_reentrant=False)
        for action in actions.flatten(0, 1).unbind(1):
            hidden, anchor = step(hidden, anchor, action, goals)
            predictions.append(anchor)
        return torch.stack(predictions, 1).reshape(batch, candidates, horizon, self.sensor_dim)


@dataclass(frozen=True)
class DualClockState:
    hidden: Tensor
    anchor: Tensor
    ticks: int


@dataclass(frozen=True)
class DualClockPending:
    hidden: Tensor
    prediction: Tensor
    anchor: Tensor
    condition: Tensor
    goal: Tensor
    ticks: int
    private: bool = False


class DualClockJEPA(HiddenContinuationJEPA):
    """Native residual work driven by an interaction boundary and its own clock.

    The factual boundary contains only the current transition. Missing fields are
    omitted from attention entirely. A learned no-action token distinguishes the
    initial boundary from any action-conditioned transition.
    """

    def __init__(self, host: nn.Module, visual_dim: int, memory_tokens: int = 2,
                 lora_rank: int = 4, mechanism: str = "dual", *, mix_scope: str = "static"):
        if mechanism not in {"dual", "event"}:
            raise ValueError("Expected dual or event clock")
        if mix_scope not in {"static", "query", "shared", "initial_query"}:
            raise ValueError("Unknown action mixing scope")
        super().__init__(host, visual_dim, memory_tokens, lora_rank, mechanism="recurrent")
        self.mechanism = mechanism
        self.mix_scope = mix_scope
        if mix_scope != "static":
            for block in self.native.transformer.layers:
                block.adaLN_modulation = WorkAdaLN(block.adaLN_modulation)
        self.roles = nn.Parameter(self.roles.new_empty(memory_tokens + 5, self.hidden_dim))
        nn.init.normal_(self.roles, std=0.02)

    def tick(self, hidden: Tensor, anchor: Tensor, goal: Tensor, condition: Tensor | None = None,
             prediction: Tensor | None = None, observed: Tensor | None = None, *, private=False) -> Tensor:
        if hidden.shape != (len(anchor), self.memory_tokens, self.hidden_dim):
            raise ValueError("Expected native hidden slots")
        if anchor.shape != goal.shape or anchor.shape != (len(hidden), self.sensor_dim):
            raise ValueError("Expected complete native anchor and goal")
        if (prediction is None) != (condition is None):
            raise ValueError("A transition boundary needs both action condition and prediction")
        if observed is not None and (prediction is None or observed.shape != anchor.shape):
            raise ValueError("A complete boundary needs its issued prediction and full observation")
        inputs = [hidden, self._embed_sensors(anchor[:, None]) + self.roles[self.memory_tokens],
                  self._embed_sensors(goal[:, None]) + self.roles[self.memory_tokens + 1]]
        if condition is None:
            # This is an explicit no-action boundary, not action_embedding(0).
            inputs.append(self.roles[self.memory_tokens + 4].expand(len(hidden), 1, -1))
            condition = hidden.new_zeros(len(hidden), 1, self.condition_dim)
        else:
            inputs.append(self._embed_sensors(prediction[:, None]) + self.roles[self.memory_tokens + 2])
            if observed is not None:
                inputs.append(self._embed_sensors(observed[:, None]) + self.roles[self.memory_tokens + 3])
        return self._run_blocks(torch.cat(inputs, dim=1), condition, private=private,
                                initial=prediction is None)[:, :self.memory_tokens]

    def initial(self, observed: Tensor, goal: Tensor) -> DualClockState:
        if observed.ndim != 2 or observed.shape[-1] != self.sensor_dim or goal.shape != observed.shape:
            raise ValueError("Expected full native initial sensors and goal")
        hidden = self.roles[:self.memory_tokens].expand(len(observed), -1, -1)
        return DualClockState(self.tick(hidden, observed, goal), observed, 1)

    def prior(self, state: DualClockState, action: Tensor, goal: Tensor, *, private=False) -> DualClockPending:
        if action.shape != (len(state.anchor), self.action_dim):
            raise ValueError("Expected native packed action [B,A]")
        condition = self.host.action_embedding(action.contiguous()[:, None])
        prediction = self._physical(state.hidden, state.anchor, condition, private=private)
        hidden = state.hidden
        ticks = state.ticks
        if self.mechanism == "dual":
            hidden = self.tick(hidden, state.anchor, goal, condition, prediction, private=private)
            ticks += 1
        return DualClockPending(hidden, prediction, state.anchor, condition, goal, ticks, private)

    def receive(self, pending: DualClockPending, observed: Tensor) -> DualClockState:
        if observed.shape != pending.anchor.shape:
            raise ValueError("Expected the full observation for the issued action")
        hidden = pending.hidden
        steps = 1 if self.mechanism == "dual" else 2
        for _ in range(steps):
            hidden = self.tick(hidden, pending.anchor, pending.goal, pending.condition,
                               pending.prediction, observed, private=pending.private)
        return DualClockState(hidden, observed, pending.ticks + steps)

    def _private_block(self, hidden: Tensor, anchor: Tensor, action: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
        pending = self.prior(DualClockState(hidden, anchor, 0), action, goal, private=True)
        state = self.receive(pending, pending.prediction)
        return state.hidden, state.anchor
