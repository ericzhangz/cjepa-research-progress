"""LeWM joint attention over a persistent token state and current evidence."""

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


class StatefulJEPA(nn.Module):
    """One state [B,K+1,D] with memory slots followed by measured/predicted sensors."""

    mechanism = "stateful_token"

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
        condition = transformer.cond_proj(condition).expand(-1, tokens.shape[1], -1)
        # The entire sequence is simultaneous: it contains no future observation.
        for block in transformer.layers:
            hidden = block(hidden, condition, causal=False)
        hidden = transformer.output_proj(transformer.norm(hidden))
        outer = self.host.model.predictor
        projection = outer.projector if hasattr(outer, "projector") else self.host.model.pred_proj
        return projection(hidden.flatten(0, 1)).reshape(*tokens.shape[:2], self.sensor_dim)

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
