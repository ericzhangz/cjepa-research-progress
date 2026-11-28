"""M8/M9 reception on the existing, full-public DINO visual arrival path.

Only ``P_B``, ``W_u`` and the type/age embeddings belong to this module's
parameters. The host's frozen visual and action modules are shared references.
There is no persistent receiver state: callers retain only committed ``frames``.
Prepared K/V are a differentiable, reconstructible cache of that same state.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PreparedReception:
    """Legal pre-arrival computation; deliberately contains no future inputs."""

    frames: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    executed_action: torch.Tensor


class AmortizedReceiver(nn.Module):
    """Prepare on X/goal/budget, then interpret a zero-write factual reference.

    ``frames`` has shape [B,L,196,458], with 1 <= L <= the original 3 frames.
    Public tokens always retain all 384 visual and all 74 proprio features.
    Actions are normalized, packed author controls before ``host.encode_act``:
    ``history_actions[B,L-1,10]`` connects the old frames, and
    ``executed_action[B,10]`` (also accepted as [B,1,10]) left the last frame.
    Goals/facts have shape [B,196,458], with an optional singleton time axis.
    A one-episode goal may broadcast over a batch. Goal action slots are absent
    fields (zeros plus goal type), never an executed zero command.

    ``fact_public`` is independently encoded with zero visual write. Future
    actions, future observations and response targets have no receiver argument.
    """

    HISTORY, GOAL, CURRENT = range(3)

    def __init__(self, model, visual_op=None):
        super().__init__()
        vision = model.encoder.base_model
        block = vision.blocks[-1]
        attention = block.attn
        if (model.encoder.emb_dim, model.proprio_dim, model.action_dim,
                model.num_hist, attention.num_heads) != (384, 74, 10, 3, 6):
            raise ValueError("M9 requires the original 468-wide, three-frame DINO PushT host")
        if tuple(attention.qkv.weight.shape) != (1152, 384):
            raise ValueError("M9 must reuse the native six-head visual QKV")
        if any(module.training for module in vision.modules()):
            raise ValueError("The shared visual encoder must be in eval mode")
        if any(parameter.requires_grad for parameter in vision.parameters()):
            raise ValueError("The shared visual encoder must remain frozen")
        if any(parameter.requires_grad for parameter in model.action_encoder.parameters()):
            raise ValueError("The actual-action encoder must remain frozen")
        if visual_op is None:
            from public_pusht_visual_arrival import PublicVisualArrival
            visual_op = PublicVisualArrival(model)
        if visual_op.patches != 196:
            raise ValueError("M9 requires the full native 196-patch public view")
        # Registering the host would expose theta as receiver parameters and
        # make a receiver checkpoint duplicate the complete world model.
        object.__setattr__(self, "_host", model)
        object.__setattr__(self, "_vision", vision)
        object.__setattr__(self, "_visual_op", visual_op)
        self.visual_dim, self.public_dim, self.action_dim = 384, 458, 10
        self.patches, self.num_hist, self.heads, self.head_dim = 196, 3, 6, 64
        factory = dict(device=attention.qkv.weight.device, dtype=attention.qkv.weight.dtype)
        self.P_B = nn.Linear(468, 384, bias=False, **factory)
        self.W_u = nn.Linear(384, 384, bias=False, **factory)
        self.type_embedding = nn.Embedding(3, 384, **factory)
        self.age_embedding = nn.Embedding(self.num_hist, 384, **factory)
        self.terminal_embedding = nn.Embedding(2, 384, **factory)
        with torch.no_grad():
            self.P_B.weight.zero_()
            self.P_B.weight[:, :384].copy_(torch.eye(384, **factory))
            self.W_u.weight.zero_()
            for embedding in (self.type_embedding, self.age_embedding, self.terminal_embedding):
                nn.init.normal_(embedding.weight, std=0.02)

    def _public(self, value, name, batch, *, broadcast=False):
        if value.ndim == 4 and value.shape[1] == 1:
            value = value[:, 0]
        if (value.ndim != 3 or value.shape[1:] != (self.patches, self.public_dim)
                or value.shape[0] not in ((1, batch) if broadcast else (batch,))):
            raise ValueError(f"{name} must retain full [B,196,458] public tokens")
        self._floating(value, name)
        return value.expand(batch, -1, -1) if broadcast else value

    def _floating(self, value, name):
        weight = self.P_B.weight
        if value.device != weight.device or value.dtype != weight.dtype:
            raise ValueError(f"{name} must use the receiver's device and floating dtype")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must be finite")

    def _action(self, action, batch):
        if action.ndim == 3 and action.shape[1] == 1:
            action = action[:, 0]
        if action.shape != (batch, self.action_dim):
            raise ValueError("executed_action must be [B,10] or [B,1,10] actual packed controls")
        self._floating(action, "executed_action")
        return action

    def _batch_field(self, value, batch, name, *, boolean=False):
        value = torch.as_tensor(value, device=self.P_B.weight.device)
        if value.ndim == 0:
            value = value.expand(batch)
        if value.shape != (batch,):
            raise ValueError(f"{name} must be a scalar or [B]")
        if boolean:
            if value.dtype != torch.bool:
                raise ValueError("done must be the original task's boolean termination flag")
        elif (value.dtype == torch.bool or not torch.isfinite(value).all()
                or (value < 0).any() or (value != value.floor()).any()):
            raise ValueError("remaining_steps must be nonnegative original-task model-step counts")
        return value

    def _remaining_encoding(self, remaining_steps):
        # Fixed sinusoidal positions in original model-step units; no fitted
        # horizon rescaling or stage classifier is introduced.
        positions = remaining_steps.to(self.P_B.weight.dtype)[:, None]
        frequency = torch.exp(torch.arange(0, self.visual_dim, 2,
                                           device=positions.device, dtype=positions.dtype)
                              * (-math.log(10000.0) / self.visual_dim))
        phase = positions * frequency
        return torch.stack((phase.sin(), phase.cos()), -1).flatten(1)

    def _native_projection(self, hidden, part):
        attention = self._vision.blocks[-1].attn
        weight = attention.qkv.weight.chunk(3, 0)[part]
        bias = None if attention.qkv.bias is None else attention.qkv.bias.chunk(3, 0)[part]
        projected = F.linear(hidden, weight, bias)
        return projected.reshape(hidden.shape[0], hidden.shape[1], self.heads,
                                 self.head_dim).transpose(1, 2)

    def prepare(self, frames, history_actions, goal_public, executed_action,
                remaining_steps, done):
        """Cache K/V before the new fact, keeping gradients through old receipts."""
        if (frames.ndim != 4 or not 1 <= frames.shape[1] <= self.num_hist
                or frames.shape[2:] != (self.patches, self.public_dim)):
            raise ValueError("frames must be the committed full [B,L<=3,196,458] window")
        self._floating(frames, "frames")
        batch, length = frames.shape[:2]
        if history_actions.shape != (batch, length - 1, self.action_dim):
            raise ValueError("L committed frames require exactly L-1 connecting actual actions")
        self._floating(history_actions, "history_actions")
        executed_action = self._action(executed_action, batch)
        goal_public = self._public(goal_public, "goal_public", batch, broadcast=True)
        remaining = self._batch_field(remaining_steps, batch, "remaining_steps")
        terminal = self._batch_field(done, batch, "done", boolean=True)
        actions = torch.cat((history_actions, executed_action[:, None]), 1)
        encoded = self._host.encode_act(actions)
        if encoded.shape != actions.shape:
            raise ValueError("The frozen native action encoder must preserve [B,L,10]")
        old = self.P_B(torch.cat((frames, encoded[:, :, None].expand(-1, -1, self.patches, -1)), -1))
        ages = torch.arange(length - 1, -1, -1, device=frames.device)
        old = old + self.age_embedding(ages)[None, :, None] + self.type_embedding.weight[self.HISTORY]
        absent_goal_action = goal_public.new_zeros(batch, self.patches, self.action_dim)
        goal = self.P_B(torch.cat((goal_public, absent_goal_action), -1))
        goal = goal + self.type_embedding.weight[self.GOAL]
        context = torch.cat((old.flatten(1, 2), goal), 1)
        context = context + (self._remaining_encoding(remaining)
                             + self.terminal_embedding(terminal.long()))[:, None]
        normalized = self._vision.blocks[-1].norm1(context)
        keys = self._native_projection(normalized, 1)
        values = self._native_projection(normalized, 2)
        # clone protects action-alignment checks from a caller mutating its
        # command tensor; neither the committed X nor K/V is detached.
        return PreparedReception(frames, keys, values, executed_action.clone())

    def finish(self, prepared, fact_public, executed_action):
        """All current patches query the causal cache, then form one native gain."""
        if not isinstance(prepared, PreparedReception):
            raise TypeError("finish requires prepare's causal PreparedReception")
        batch, length = prepared.frames.shape[:2]
        expected = (batch, self.heads, (length + 1) * self.patches, self.head_dim)
        if prepared.keys.shape != expected or prepared.values.shape != expected:
            raise ValueError("Prepared K/V must cover every old and goal patch")
        fact = self._public(fact_public, "fact_public", batch)
        executed = self._action(executed_action, batch)
        if not torch.equal(executed, prepared.executed_action):
            raise ValueError("The fact must align with the same action already executed at prepare")
        encoded = self._host.encode_act(executed[:, None])[:, 0]
        current = self.P_B(torch.cat((fact, encoded[:, None].expand(-1, self.patches, -1)), -1))
        current = current + self.type_embedding.weight[self.CURRENT]
        query = self._native_projection(self._vision.blocks[-1].norm1(current), 0)
        attention = ((query @ prepared.keys.transpose(-1, -2)) / math.sqrt(self.head_dim)).softmax(-1)
        mixed = (attention @ prepared.values).transpose(1, 2).reshape(batch, self.patches, self.visual_dim)
        response = self._vision.blocks[-1].attn.proj(mixed)
        gain = self.W_u(response.mean(1))
        if not torch.isfinite(gain).all():
            raise FloatingPointError("M9 produced a nonfinite native visual write")
        return gain.reshape(batch, self.heads, 1, self.head_dim)

    def receive(self, prepared, visual_cache, fact_public, executed_action):
        """Finish M9, use unchanged read_visual, append full z+, then crop to 3.

        ``visual_cache`` is prepare_visual's cache for the current actual RGB.
        ``fact_public`` must use that image's independent zero-write visual
        reference and actual proprio. No receipt gain is kept after this call.
        """
        gain = self.finish(prepared, fact_public, executed_action)
        formed_visual, visual_details = self._visual_op.read_visual(visual_cache, gain)
        fact = self._public(fact_public, "fact_public", prepared.frames.shape[0])
        if formed_visual.shape != fact[..., :self.visual_dim].shape:
            raise ValueError("Native visual reception must retain every factual patch")
        formed_public = torch.cat((formed_visual, fact[..., self.visual_dim:]), -1)
        new_frames = torch.cat((prepared.frames, formed_public[:, None]), 1)[:, -self.num_hist:]
        return new_frames, gain, dict(formed_public=formed_public, visual=visual_details)
