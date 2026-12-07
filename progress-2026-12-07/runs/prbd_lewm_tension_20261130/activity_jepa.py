"""Persistent evidence update and goal-conditioned native latent rollouts."""
import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__:
    from .lewm_context import LatentContext, Predict
else:
    from lewm_context import LatentContext, Predict


class Activity(NamedTuple):
    context: LatentContext
    work: Tensor


class Prepared(NamedTuple):
    activity: Activity
    action: Tensor
    prior: Tensor
    goal: Tensor


class ObjectiveTerms(NamedTuple):
    contrastive: Tensor
    progress: Tensor
    manifold: Tensor


class ActivityJEPA(nn.Module):
    def __init__(self, dim: int, heads: int, work_tokens: int = 4):
        super().__init__()
        if work_tokens < 1:
            raise ValueError("work_tokens must be positive")
        if dim < 1 or heads < 1 or dim % heads:
            raise ValueError("dim must be positive and divisible by positive heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.seed = nn.Parameter(nn.init.orthogonal_(torch.empty(work_tokens, dim)))
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def start(self, observation: Tensor, history_size: int) -> Activity:
        context = LatentContext.start(observation, history_size)
        return Activity(context, self.seed.expand(observation.shape[0], -1, -1))

    def prepare(self, activity: Activity, action: Tensor, goal: Tensor, predict: Predict) -> Prepared:
        prior = activity.context.prior(action, predict)
        return Prepared(activity, action, prior, goal)

    def _keys_and_values(self, evidence: Tensor) -> tuple[Tensor, Tensor]:
        heads = (self.heads, self.head_dim)
        key = self.k_proj(F.normalize(evidence, dim=-1)).unflatten(-1, heads)
        value = self.v_proj(evidence).unflatten(-1, heads)
        return key, value

    def _gated_read(self, query: Tensor, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        query = self.q_proj(query).unflatten(-1, (self.heads, self.head_dim))
        score = (query * key).sum(dim=-1) / math.sqrt(self.head_dim)
        gate = torch.tanh(score.abs())
        return self.out_proj((gate[..., None] * value).flatten(-2)), gate

    def _delta(self, base: Tensor, goal: Tensor, key: Tensor, value: Tensor) -> Tensor:
        # Keep the distance in this query, so the modulation vanishes at the goal.
        read, _ = self._gated_read((goal - base)[:, None], key, value)
        return read.mean(dim=1)

    def receive(self, prepared: Prepared, observation: Tensor) -> tuple[Activity, Tensor, Tensor]:
        """Update work from a real arrival, and anchor the committed token at it."""
        activity, action, prior, goal = prepared
        error = observation - prior
        shape = (observation.shape[-1],)
        query = F.layer_norm(activity.work, shape) + F.layer_norm(goal - observation, shape)[:, None]
        write, gate = self._gated_read(query, *self._keys_and_values(error[:, None]))
        work = activity.work + write
        delta = self._delta(observation, goal, *self._keys_and_values(work))
        context = activity.context.commit(action, observation + delta)
        return Activity(context, work), gate, delta

    def forward(self, prepared: Prepared, observation: Tensor) -> Activity:
        return self.receive(prepared, observation)[0]

    def rollout(self, activity: Activity, plans: Tensor, goal: Tensor, predict: Predict,
                *, return_deltas: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """Expand private candidates with the same read at each native prediction."""
        batch, candidates, horizon, _ = plans.shape
        if horizon < 1:
            raise ValueError("need at least one candidate action block")
        branch = activity.context.repeat_interleave(candidates)
        goal = goal.repeat_interleave(candidates, dim=0)
        key, value = self._keys_and_values(activity.work)
        key = key.repeat_interleave(candidates, dim=0)
        value = value.repeat_interleave(candidates, dim=0)
        predictions = []
        deltas = []
        for action in plans.flatten(0, 1).unbind(1):
            base = branch.prior(action, predict)
            delta = self._delta(base, goal, key, value)
            prediction = base + delta
            branch = branch.commit(action, prediction)
            predictions.append(prediction)
            if return_deltas:
                deltas.append(delta)
        future = torch.stack(predictions, dim=1).reshape(batch, candidates, horizon, -1)
        if return_deltas:
            return future, torch.stack(deltas, dim=1).reshape_as(future)
        return future


def objective_terms(prediction: Tensor, factual: Tensor, initial: Tensor,
                    receipt_deltas: Tensor) -> ObjectiveTerms:
    """Contrast recorded goals, penalize backward steps, and anchor physical latents."""
    goals = factual[:, -1].detach()
    unit_goals = F.normalize(goals, dim=-1)
    unit_prediction = F.normalize(prediction, dim=-1)
    logits = unit_prediction[:, -1] @ unit_goals.T
    labels = torch.arange(len(goals), device=goals.device)
    equal = (goals[:, None] == goals[None]).all(dim=-1)
    duplicates = equal & (labels[:, None] != labels[None])
    contrastive = F.cross_entropy(logits.masked_fill(duplicates, -torch.inf), labels)
    alignment = (unit_prediction * unit_goals[:, None]).sum(dim=-1)
    initial_alignment = (F.normalize(initial.detach(), dim=-1) * unit_goals).sum(dim=-1, keepdim=True)
    alignment = torch.cat((initial_alignment, alignment), dim=1)
    progress = F.relu(alignment[:, :-1] - alignment[:, 1:]).mean()
    manifold = receipt_deltas.square().mean() + F.mse_loss(prediction[:, -1], goals)
    return ObjectiveTerms(contrastive, progress, manifold)


def objective(prediction: Tensor, factual: Tensor, initial: Tensor,
              receipt_deltas: Tensor, beta: float = 0.1) -> Tensor:
    terms = objective_terms(prediction, factual, initial, receipt_deltas)
    return terms.contrastive + terms.progress + beta * terms.manifold
