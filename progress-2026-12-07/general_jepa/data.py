"""Offline temporal sampling without task, reward, or physics supervision.

An episode contains only observed states/latents and the actions between them.
Future pairs describe recorded temporal order. Cross-trajectory, reverse, and
perturbed-model pairs are *unlabeled contrasts*, not evidence of impossibility.

The local PUSHT_COMPACT.pt asset can be loaded with ``state_key="latents"``.
Its split, shape, source, and other metadata are deliberately not consumed.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Episode:
    """``actions[t]`` is the recorded action from states[t] to states[t+1]."""

    states: Tensor
    actions: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.states, Tensor) or not isinstance(self.actions, Tensor):
            raise TypeError("Episode states and actions must be tensors")
        if self.states.ndim < 2 or self.actions.ndim < 2:
            raise ValueError("States and actions require time and feature dimensions")
        if len(self.states) < 2 or len(self.actions) != len(self.states) - 1:
            raise ValueError("An episode needs T >= 2 states and exactly T-1 actions")
        if self.states.device != self.actions.device:
            raise ValueError("States and actions must be on the same device")
        if not torch.isfinite(self.states).all() or not torch.isfinite(self.actions).all():
            raise ValueError("Episode states and actions must be finite")
        if self.states.requires_grad or self.actions.requires_grad:
            raise ValueError("Offline episode tensors must not require gradients")


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _offsets(values: Sequence[int]) -> tuple[int, ...]:
    result = tuple(_positive_int(value, "future offset") for value in values)
    if not result or len(set(result)) != len(result):
        raise ValueError("future_offsets must contain distinct positive integers")
    return result


class OfflineEpisodeDataset(Dataset):
    """Recorded transitions plus explicit future and unlabeled-pair samplers.

    ``__getitem__`` returns a recorded (s, a, s_next) transition. Sampling uses
    a caller-owned CPU torch.Generator and never steps an environment. Offsets
    are measured from s, so offset 1 chooses s_next as the future goal.
    """

    def __init__(
        self, episodes: Sequence[Episode], *, future_offsets: Sequence[int] = (1,)
    ) -> None:
        self.episodes = tuple(episodes)
        if not self.episodes:
            raise ValueError("At least one episode is required")
        if not all(isinstance(episode, Episode) for episode in self.episodes):
            raise TypeError("episodes must contain Episode objects")
        self.future_offsets = _offsets(future_offsets)
        first = self.episodes[0]
        self._transition_ends = []
        total = 0
        for episode in self.episodes:
            for name in ("states", "actions"):
                value, reference = getattr(episode, name), getattr(first, name)
                if (value.shape[1:], value.dtype, value.device) != (
                    reference.shape[1:], reference.dtype, reference.device
                ):
                    raise ValueError(f"All episodes must have matching {name} shape, dtype, and device")
            total += len(episode.actions)
            self._transition_ends.append(total)

    @classmethod
    def from_pt(
        cls,
        path: str | Path,
        *,
        state_key: str = "states",
        action_key: str = "actions",
        future_offsets: Sequence[int] = (1,),
    ) -> OfflineEpisodeDataset:
        """Read a tensor-only .pt episode list or {"episodes": [...]} mapping.

        Only the two explicitly selected fields of each episode are consumed;
        additional metadata never selects examples or supplies model labels.
        Use state_key="latents" for the existing PUSHT_COMPACT.pt format.
        """
        payload = torch.load(path, map_location="cpu", weights_only=True)
        records = payload["episodes"] if isinstance(payload, Mapping) else payload
        if not isinstance(records, (list, tuple)):
            raise ValueError("Expected a list of episode mappings")
        episodes = []
        for record in records:
            if not isinstance(record, Mapping):
                raise ValueError("Each serialized episode must be a mapping")
            episodes.append(Episode(record[state_key], record[action_key]))
        return cls(episodes, future_offsets=future_offsets)

    def __len__(self) -> int:
        return self._transition_ends[-1]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect_right(self._transition_ends, index)
        previous_end = self._transition_ends[episode_index - 1] if episode_index else 0
        time_index = index - previous_end
        episode = self.episodes[episode_index]
        return {
            "s": episode.states[time_index],
            "a": episode.actions[time_index],
            "s_next": episode.states[time_index + 1],
            "episode_index": torch.tensor(episode_index),
            "time_index": torch.tensor(time_index),
        }

    def _sample_windows(
        self, batch_size: int, offsets: Sequence[int], generator: torch.Generator | None
    ) -> tuple[list[int], list[int], list[int]]:
        """Uniform over valid (episode, start, offset) records without expansion."""
        _positive_int(batch_size, "batch_size")
        offsets = _offsets(offsets)
        if any(offset >= max(len(episode.states) for episode in self.episodes) for offset in offsets):
            raise ValueError("No episode supports one or more requested future offsets")
        blocks, cumulative = [], []
        total = 0
        for episode_index, episode in enumerate(self.episodes):
            for offset in offsets:
                count = len(episode.states) - offset
                if count > 0:
                    blocks.append((episode_index, offset))
                    total += count
                    cumulative.append(total)
        if not blocks:
            raise ValueError("No episode supports the requested future offsets")
        draws = torch.randint(total, (batch_size,), generator=generator).tolist()
        episode_indices, time_indices, chosen_offsets = [], [], []
        for draw in draws:
            block_index = bisect_right(cumulative, draw)
            episode_index, offset = blocks[block_index]
            previous_end = cumulative[block_index - 1] if block_index else 0
            episode_indices.append(episode_index)
            time_indices.append(draw - previous_end)
            chosen_offsets.append(offset)
        return episode_indices, time_indices, chosen_offsets

    def _gather(self, field: str, episodes: list[int], times: list[int]) -> Tensor:
        return torch.stack([
            getattr(self.episodes[episode], field)[time]
            for episode, time in zip(episodes, times)
        ])

    def sample_forward(
        self,
        batch_size: int,
        *,
        future_offsets: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Sample factual transitions and later recorded goals in the same episode."""
        episodes, times, offsets = self._sample_windows(
            batch_size, self.future_offsets if future_offsets is None else future_offsets, generator
        )
        goal_times = [time + offset for time, offset in zip(times, offsets)]
        return {
            "s": self._gather("states", episodes, times),
            "a": self._gather("actions", episodes, times),
            "s_next": self._gather("states", episodes, [time + 1 for time in times]),
            "goal": self._gather("states", episodes, goal_times),
            "episode_index": torch.tensor(episodes),
            "time_index": torch.tensor(times),
            "goal_time_index": torch.tensor(goal_times),
        }

    def sample_unlabeled_pairs(
        self,
        batch_size: int,
        *,
        kind: str,
        offsets: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor | str]:
        """Sample contrasts with known provenance and unknown reachability.

        Temporal reversal does not prove irreversibility. Different recorded
        episodes do not prove that their states cannot be connected.
        """
        _positive_int(batch_size, "batch_size")
        if kind == "reverse":
            episodes, earlier, chosen_offsets = self._sample_windows(
                batch_size, self.future_offsets if offsets is None else offsets, generator
            )
            times = [time + offset for time, offset in zip(earlier, chosen_offsets)]
            goal_episodes, goal_times = episodes, earlier
        elif kind == "cross_trajectory":
            if offsets is not None:
                raise ValueError("offsets have no temporal meaning across trajectories")
            if len(self.episodes) < 2:
                raise ValueError("Cross-trajectory contrasts require at least two episodes")
            episodes = torch.randint(len(self.episodes), (batch_size,), generator=generator).tolist()
            other = torch.randint(len(self.episodes) - 1, (batch_size,), generator=generator).tolist()
            goal_episodes = [value + (value >= episode) for value, episode in zip(other, episodes)]
            times = [int(torch.randint(len(self.episodes[e].states), (), generator=generator)) for e in episodes]
            goal_times = [int(torch.randint(len(self.episodes[e].states), (), generator=generator)) for e in goal_episodes]
        else:
            raise ValueError("kind must be 'cross_trajectory' or 'reverse'")
        return {
            "s": self._gather("states", episodes, times),
            "goal": self._gather("states", goal_episodes, goal_times),
            "episode_index": torch.tensor(episodes),
            "time_index": torch.tensor(times),
            "goal_episode_index": torch.tensor(goal_episodes),
            "goal_time_index": torch.tensor(goal_times),
            "pair_kind": kind,
            "supervision": "unlabeled",
        }

    def sample_perturbed_rollout(
        self,
        batch_size: int,
        *,
        horizon: int,
        rollout_adapter: nn.Module,
        action_transform: Callable[[Tensor], Tensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor | str]:
        """Run an optional caller-supplied frozen LeWM adapter on changed actions.

        Adapter forward(s, actions) must return [batch, horizon, *state_shape],
        excluding the initial state. All parameters must already be frozen and
        every module must be in evaluation mode. Generated endpoints carry no
        success, feasibility, reward, or ground-truth supervision.
        """
        _positive_int(horizon, "horizon")
        if not isinstance(rollout_adapter, nn.Module):
            raise TypeError("rollout_adapter must be a frozen torch.nn.Module")
        if any(module.training for module in rollout_adapter.modules()):
            raise ValueError("The rollout adapter must be in evaluation mode")
        if any(parameter.requires_grad for parameter in rollout_adapter.parameters()):
            raise ValueError("The rollout adapter parameters must be frozen")
        episodes, times, _ = self._sample_windows(batch_size, (horizon,), generator)
        starts = self._gather("states", episodes, times)
        original_actions = torch.stack([
            self.episodes[episode].actions[time:time + horizon]
            for episode, time in zip(episodes, times)
        ])
        with torch.inference_mode():
            actions = action_transform(original_actions.clone())
            if not isinstance(actions, Tensor) or actions.shape != original_actions.shape:
                raise ValueError("action_transform must preserve the action tensor shape")
            if actions.dtype != original_actions.dtype or actions.device != original_actions.device:
                raise ValueError("action_transform must preserve action dtype and device")
            if not torch.isfinite(actions).all():
                raise ValueError("Perturbed actions must be finite")
            if not (actions != original_actions).flatten(1).any(dim=1).all():
                raise ValueError("Every action sequence must actually be perturbed")
            predictions = rollout_adapter(starts.clone(), actions.clone())
            expected_shape = (batch_size, horizon, *starts.shape[1:])
            if not isinstance(predictions, Tensor) or predictions.shape != expected_shape:
                raise ValueError(f"rollout_adapter must return shape {expected_shape}")
            if predictions.dtype != starts.dtype or predictions.device != starts.device:
                raise ValueError("Rollout predictions must preserve state dtype and device")
            if not torch.isfinite(predictions).all():
                raise ValueError("Rollout predictions must be finite")
        # Training consumers need ordinary constant tensors, not inference tensors
        # that autograd cannot save when differentiating a downstream model.
        actions, predictions = actions.clone(), predictions.clone()
        return {
            "s": starts,
            "actions": actions,
            "original_actions": original_actions,
            "rollout_states": predictions,
            "goal": predictions[:, -1],
            "episode_index": torch.tensor(episodes),
            "time_index": torch.tensor(times),
            "pair_kind": "perturbed_rollout",
            "supervision": "unlabeled",
        }
