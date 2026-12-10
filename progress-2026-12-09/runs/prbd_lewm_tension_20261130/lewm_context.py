# Shared native LeWM action/context alignment for physical and private trajectories.
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


Predict = Callable[[Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class LatentContext:
    """Committed tokens and actions linking adjacent tokens, oldest first."""
    states: Tensor
    actions: Tensor | None
    history_size: int

    @classmethod
    def start(cls, first: Tensor, history_size: int = 3) -> LatentContext:
        if first.ndim != 2 or not isinstance(history_size, int) or history_size < 1:
            raise ValueError("need batched initial embeddings and a positive history_size")
        return cls(first[:, None], None, history_size)

    @property
    def current(self) -> Tensor:
        return self.states[:, -1]

    def _append_action(self, action: Tensor) -> Tensor:
        if action.ndim != 2 or action.shape[0] != self.states.shape[0]:
            raise ValueError("need one action block per batch row")
        return action[:, None] if self.actions is None else torch.cat((self.actions, action[:, None]), 1)

    def prior(self, action: Tensor, predict: Predict, *, revision: Tensor | None = None) -> Tensor:
        states = self.states
        if revision is not None:
            if revision.shape != self.current.shape or revision.dtype != states.dtype or revision.device != states.device:
                raise ValueError("revision must match the native latent batch")
            states = torch.cat((states[:, :-1], (self.current + revision)[:, None]), dim=1)
        result = predict(states, self._append_action(action))
        if result.shape != self.current.shape:
            raise ValueError("predict must return the last prediction with shape [batch, dim]")
        return result

    def commit(self, action: Tensor, state: Tensor) -> LatentContext:
        if state.shape != self.current.shape:
            raise ValueError("new token must match current token shape")
        states = torch.cat((self.states, state[:, None]), 1)[:, -self.history_size:]
        actions = self._append_action(action)
        return LatentContext(states, actions[:, actions.shape[1] - (states.shape[1] - 1):], self.history_size)

    def repeat_interleave(self, n: int) -> LatentContext:
        actions = None if self.actions is None else self.actions.repeat_interleave(n, dim=0)
        return LatentContext(self.states.repeat_interleave(n, dim=0), actions, self.history_size)

    def rollout(self, actions: Tensor, predict: Predict, *, revision: Tensor | None = None) -> Tensor:
        if actions.ndim != 3 or actions.shape[1] < 1:
            raise ValueError("need at least one candidate action block per batch row")
        branch = self
        predictions = []
        for action in actions.unbind(1):
            state = branch.prior(action, predict, revision=revision)
            predictions.append(state)
            branch = branch.commit(action, state)
        return torch.stack(predictions, dim=1)
