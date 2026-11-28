"""Shared native DINO predictor with private factual-condition prefixes (M6/M7).

The empty-condition branch calls ``forecast_from_committed``.  Nonempty calls
reuse the same author rollout and predictor parameters with the declared prefix
mask; they neither encode observations nor receive/commit a factual arrival.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math
import types

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from public_pusht_visual_arrival import CommittedDINO, forecast_from_committed


@contextmanager
def checkpoint_native_predictor(model, enabled=True):
    """Recompute native blocks without changing their operations or parameters.

    This temporary wrapper also bounds memory for EMPTY calls.  The actual
    author rollout/forward is still used, and the original method is restored
    before returning.  Inputs and intermediate receipts are never detached.
    """
    if not enabled or not torch.is_grad_enabled():
        yield
        return
    transformer = model.predictor.transformer
    original = transformer.forward

    def forward(this, value):
        for attention, feedforward in this.layers:
            def block(current, attn=attention, ff=feedforward):
                current = attn(current) + current
                return ff(current) + current
            value = checkpoint(block, value, use_reentrant=False)
        return this.norm(value)

    transformer.forward = types.MethodType(forward, transformer)
    try:
        yield
    finally:
        transformer.forward = original


def prefix_attention_mask(native_mask, prefix_tokens, native_tokens):
    """M6: all E sees E only; H sees E and the unchanged native mask."""
    if prefix_tokens < 1 or native_tokens < 1:
        raise ValueError("The conditional mask requires nonempty prefix and native tokens")
    native = native_mask[..., :native_tokens, :native_tokens].bool()
    if native.shape[-2:] != (native_tokens, native_tokens):
        raise ValueError("Native window exceeds the bound frame-causal mask")
    mask = native.new_ones(1, 1, prefix_tokens + native_tokens,
                          prefix_tokens + native_tokens)
    mask[..., :prefix_tokens, prefix_tokens:] = False
    mask[..., prefix_tokens:, prefix_tokens:] = native
    return mask


@dataclass
class ResponsePrediction:
    """Full author trajectory plus future public means and normalized moments."""
    trajectory: dict
    tokens: torch.Tensor
    mean: dict
    moments: dict
    history_length: int

    @property
    def future_tokens(self):
        return self.tokens[:, self.history_length:]

    def expected_goal_cost(self, encoded_goal, alpha):
        return native_expected_goal_cost(self.mean, self.moments, encoded_goal, alpha)


def native_expected_goal_cost(mean, moments, encoded_goal, alpha):
    """M7 in the original full-feature goal-MSE units, one score per horizon.

    ``alpha`` must be supplied from the calling task's bound objective.  The
    released configuration has several planning alpha values, so this helper
    does not silently choose a different objective.
    """
    visual = mean["visual"]
    goal_visual = encoded_goal["visual"]
    if (visual.ndim != 4 or goal_visual.ndim != 4 or goal_visual.shape[1] != 1
            or goal_visual.shape[0] not in (1, visual.shape[0])
            or goal_visual.shape[2:] != visual.shape[2:]
            or moments["visual"].shape != visual.shape[:-1]):
        raise ValueError("Goal must be one full encoded frame matching the predicted visual features")
    cost_visual = (moments["visual"].mean(-1)
                   - 2 * (visual * goal_visual).mean((-2, -1))
                   + goal_visual.square().mean((-2, -1)))
    result = {"visual": cost_visual}
    if "proprio" in mean:
        proprio, goal_proprio = mean["proprio"], encoded_goal["proprio"]
        if (proprio.ndim != 3 or goal_proprio.ndim != 3 or goal_proprio.shape[1] != 1
                or goal_proprio.shape[0] not in (1, proprio.shape[0])
                or goal_proprio.shape[-1] != proprio.shape[-1]
                or moments["proprio"].shape != proprio.shape[:-1]):
            raise ValueError("Goal must match original patch-0 public proprio")
        if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be the finite nonnegative bound task coefficient")
        cost_proprio = (moments["proprio"] - 2 * (proprio * goal_proprio).mean(-1)
                       + goal_proprio.square().mean(-1))
        result.update(proprio=cost_proprio, total=cost_visual + alpha * cost_proprio)
    else:
        result["total"] = cost_visual
    return result


def physical_calibration_loss(prediction, actual, proprio_weight):
    """Full public mean/moment calibration; labels are independent fixed facts.

    Only labels are detached here.  During a theta update the caller supplies
    detached committed states, so this physical risk does not update psi.
    Proprio is exactly the host's public patch-0 74-channel group.
    """
    losses = {}
    for name in prediction.mean:
        target = actual[name].detach()
        mean = prediction.mean[name]
        if target.shape != mean.shape or not torch.isfinite(target).all():
            raise ValueError(f"Actual {name} must match every complete future public feature")
        losses[name + "_mean"] = F.mse_loss(mean, target)
        target_moment = target.square().mean(-1)
        losses[name + "_moment"] = F.mse_loss(prediction.moments[name], target_moment)
    total = losses["visual_mean"] + losses["visual_moment"]
    if "proprio" in prediction.mean:
        if proprio_weight is None:
            # The author's None setting averages every public feature equally.
            visual_dim = prediction.mean["visual"].shape[-1]
            proprio_dim = prediction.mean["proprio"].shape[-1]
            total = (visual_dim * total + proprio_dim * (
                losses["proprio_mean"] + losses["proprio_moment"])) / (visual_dim + proprio_dim)
        else:
            if (not isinstance(proprio_weight, (int, float))
                    or not math.isfinite(proprio_weight) or proprio_weight < 0):
                raise ValueError("Use the host's finite nonnegative proprio loss coefficient")
            total = total + proprio_weight * (losses["proprio_mean"] + losses["proprio_moment"])
    losses["total"] = total
    return losses


class _ConditionalCommittedDINO(CommittedDINO):
    """Override only the author's private prediction hook, retaining its loop."""
    def __init__(self, response, frames, future_actions, conditions, prediction_trace):
        super().__init__(response.host, frames, prediction_trace=prediction_trace)
        self.response = response
        self.future_actions = future_actions
        self.conditions = conditions

    def _rollout_condition(self, observation):
        return {"advance": 0}

    def _rollout_encode(self, observation, actions, condition):
        # The extra object is only private predictor metadata.  Factual input
        # binding remains exactly CommittedDINO's original implementation.
        return super()._rollout_encode(observation, actions, None)

    def _rollout_prediction(self, window, condition):
        value = self.response.predict_conditional_window(
            window, self.future_actions, self.conditions, advance=condition["advance"])
        condition["advance"] += 1
        prediction = value[:, -1:]
        self.prediction_trace.append(prediction)
        return prediction


class NativeConditionalResponse(nn.Module):
    """M6 shared predictor and M7 moment readout on the current committed path.

    Conditions are tuples ``(positive_lag, full_public_frame[B,P,V+Dp])`` and
    must be strictly earlier than the requested endpoint.  Each call retains
    every condition as its lag becomes zero/negative during private rollout.
    Action descriptors retain every complete future block, with relative lags.
    """
    def __init__(self, model, *, checkpoint_blocks=True):
        super().__init__()
        if type(model).__name__ != "VWorldModel" or model.condition_dim != 0:
            raise TypeError("Only the existing Vanilla DINO host is supported")
        self.host = model
        self.checkpoint_blocks = checkpoint_blocks
        self.visual_dim = model.encoder.emb_dim
        self.proprio_dim = model.proprio_dim
        self.public_dim = self.visual_dim + self.proprio_dim
        self.width = model.emb_dim
        self.patches = model.predictor.pos_embedding.shape[1] // model.num_hist
        model.requires_grad_(False)
        model.predictor.requires_grad_(True)
        # Two explicit field types; missing slots are not executed zero actions.
        self.prefix_type = nn.Embedding(2, self.width)
        self.prefix_time = nn.Linear(self.width, self.width, bias=False)
        self.visual_moment = nn.Linear(self.width, 1)
        self.proprio_moment = nn.Linear(self.width, 1) if self.proprio_dim else None
        with torch.no_grad():
            self.prefix_time.weight.copy_(torch.eye(self.width))
            nn.init.normal_(self.prefix_type.weight, std=.02)
            nn.init.zeros_(self.visual_moment.weight)
            nn.init.zeros_(self.visual_moment.bias)
            if self.proprio_moment is not None:
                nn.init.zeros_(self.proprio_moment.weight)
                nn.init.zeros_(self.proprio_moment.bias)
        reference = next(model.predictor.parameters())
        self.to(device=reference.device, dtype=reference.dtype)
        self.train(model.training)

    def train(self, mode=True):
        super().train(mode)
        # Parameter freezing alone does not disable encoder dropout.
        self.host.encoder.eval()
        self.host.action_encoder.eval()
        if self.host.proprio_encoder is not None:
            self.host.proprio_encoder.eval()
        if self.host.decoder is not None:
            self.host.decoder.eval()
        return self

    def theta_parameters(self):
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def _validate(self, frames, history_actions, future_actions, conditions):
        if (frames.ndim != 4 or not 1 <= frames.shape[1] <= self.host.num_hist
                or frames.shape[2:] != (self.patches, self.public_dim)):
            raise ValueError("Require complete committed [B,L,P,visual+proprio] frames")
        if (history_actions.ndim != 3 or history_actions.shape[1] != frames.shape[1] - 1
                or future_actions.ndim != 3 or future_actions.shape[1] < 1):
            raise ValueError("Supply L-1 real connecting actions and at least one complete future block")
        count, horizon = future_actions.shape[:2]
        action_width = self.host.action_encoder.patch_embed.in_channels
        if (frames.shape[0] not in (1, count) or history_actions.shape[0] not in (1, count)
                or history_actions.shape[-1] != action_width or future_actions.shape[-1] != action_width):
            raise ValueError("Action blocks and batches must match the bound host")
        tensors = [frames, history_actions, future_actions]
        lags = []
        for item in conditions:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError("Each condition is (relative lag, full public factual frame)")
            lag, frame = item
            if (isinstance(lag, bool) or not isinstance(lag, int) or not 1 <= lag < horizon):
                raise ValueError("Factual conditions must be strictly before the future endpoint")
            if (not isinstance(frame, torch.Tensor) or frame.ndim != 3
                    or frame.shape[0] not in (1, count)
                    or frame.shape[1:] != (self.patches, self.public_dim)):
                raise ValueError("Every condition must retain the complete public factual frame")
            tensors.append(frame)
            lags.append(lag)
        if len(set(lags)) != len(lags):
            raise ValueError("At most one complete factual condition may occupy each lag")
        reference = next(self.host.predictor.parameters())
        if any(tensor.device != reference.device or tensor.dtype != reference.dtype for tensor in tensors):
            raise ValueError("Committed frames, actions and conditions must match predictor dtype/device")
        if any(not torch.isfinite(tensor).all() for tensor in tensors):
            raise ValueError("All factual and action inputs must be finite")

    def _relative_time(self, lags, like):
        positions = torch.as_tensor(lags, dtype=like.dtype, device=like.device)[:, None]
        frequency = torch.exp(torch.arange(0, self.width, 2, dtype=like.dtype,
                                          device=like.device) * (-math.log(10000.) / self.width))
        encoding = like.new_zeros(len(lags), self.width)
        encoding[:, 0::2] = torch.sin(positions * frequency)
        encoding[:, 1::2] = torch.cos(positions * frequency[:self.width // 2])
        return self.prefix_time(encoding)

    def _prefix(self, future_actions, conditions, advance):
        count, horizon = future_actions.shape[:2]
        encoded_actions = self.host.encode_act(future_actions)
        action_tokens = F.pad(encoded_actions, (self.public_dim, 0))
        action_tokens = (action_tokens + self.prefix_type.weight[0]
                         + self._relative_time(list(range(1 - advance, horizon + 1 - advance)), action_tokens))
        pieces = [action_tokens]
        # Spatial positions reuse the original predictor's first-frame entries.
        spatial = self.host.predictor.pos_embedding[:, :self.patches]
        for lag, frame in conditions:
            token = F.pad(frame.expand(count, -1, -1), (0, self.host.action_dim))
            token = (token + spatial + self.prefix_type.weight[1]
                     + self._relative_time([lag - advance], token))
            pieces.append(token)
        return torch.cat(pieces, 1)

    @staticmethod
    def _attention(attention, value, mask):
        batch, tokens, _ = value.shape
        pieces = attention.to_qkv(attention.norm(value)).chunk(3, -1)
        q, k, v = [piece.reshape(batch, tokens, attention.heads, -1).transpose(1, 2)
                   for piece in pieces]
        value = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=attention.dropout.p if attention.training else 0.,
            scale=attention.scale)
        return attention.to_out(value.transpose(1, 2).reshape(batch, tokens, -1))

    def predict_conditional_window(self, window, future_actions, conditions, *, advance=0):
        """Shared native blocks; private E never reads native H at any layer."""
        native = window.flatten(1, 2)
        prefix = self._prefix(future_actions, conditions, advance)
        native = native + self.host.predictor.pos_embedding[:, :native.shape[1]]
        value = self.host.predictor.dropout(torch.cat((prefix, native), 1))
        prefix_count, native_count = prefix.shape[1], native.shape[1]
        transformer = self.host.predictor.transformer
        for attention, feedforward in transformer.layers:
            mask = prefix_attention_mask(attention.bias.to(value.device), prefix_count, native_count)

            def block(current, attn=attention, ff=feedforward, visible=mask):
                current = self._attention(attn, current, visible) + current
                return ff(current) + current

            if self.checkpoint_blocks and torch.is_grad_enabled():
                value = checkpoint(block, value, use_reentrant=False)
            else:
                value = block(value)
        value = transformer.norm(value)[:, prefix_count:]
        return value.unflatten(1, window.shape[1:3])

    def rollout(self, frames, history_actions, future_actions, conditions=()):
        conditions = tuple(conditions)
        self._validate(frames, history_actions, future_actions, conditions)
        prediction_trace = []
        if not conditions:
            with checkpoint_native_predictor(self.host, self.checkpoint_blocks):
                trajectory, tokens = forecast_from_committed(
                    self.host, frames, history_actions, future_actions,
                    prediction_trace=prediction_trace)
        else:
            count = future_actions.shape[0]
            actions = torch.cat((history_actions.expand(count, -1, -1), future_actions), 1)
            observation = {"visual": frames[..., :self.visual_dim]}
            trajectory, tokens = _ConditionalCommittedDINO(
                self, frames, future_actions, conditions, prediction_trace).rollout(observation, actions)
        history = frames.shape[1]
        if len(prediction_trace) != future_actions.shape[1]:
            raise AssertionError("Each future endpoint requires its raw native prediction")
        # Private rollout tokens replace earlier outgoing action slots with the
        # next supplied control. Moments consume the actual endpoint activation,
        # before that bookkeeping replacement, at every requested horizon.
        future = torch.cat(prediction_trace, 1)
        mean = {name: value[:, history:] for name, value in trajectory.items()}
        moments = {"visual": mean["visual"].square().mean(-1)
                   + F.softplus(self.visual_moment(future).squeeze(-1))}
        if self.proprio_dim:
            moments["proprio"] = (mean["proprio"].square().mean(-1)
                                   + F.softplus(self.proprio_moment(future[:, :, 0]).squeeze(-1)))
        return ResponsePrediction(trajectory, tokens, mean, moments, history)

    def forward(self, frames, history_actions, future_actions, conditions=()):
        return self.rollout(frames, history_actions, future_actions, conditions)

    def calibration_loss(self, prediction, actual):
        return physical_calibration_loss(prediction, actual, self.host.proprio_loss_weight)


def prepend_actual_event(executed_action, actual_public_frame, future_actions, conditions=()):
    """M5: source has H+1 blocks and the true arrival at lag 1.

    The destination already links this action in factual history; it receives
    only ``future_actions`` and shifted-back ``conditions``, never a lag-0 fact.
    """
    if (executed_action.ndim != 3 or executed_action.shape[1] != 1
            or future_actions.ndim != 3
            or executed_action.shape[0] not in (1, future_actions.shape[0])
            or executed_action.shape[-1] != future_actions.shape[-1]):
        raise ValueError("The actual event must contain one aligned complete executed action block")
    actions = torch.cat((executed_action.expand(future_actions.shape[0], -1, -1), future_actions), 1)
    return actions, ((1, actual_public_frame),) + tuple((lag + 1, fact) for lag, fact in conditions)
