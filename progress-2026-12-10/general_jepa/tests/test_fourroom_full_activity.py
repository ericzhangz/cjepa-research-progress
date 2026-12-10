from types import SimpleNamespace

import numpy as np
import torch

from general_jepa import fourroom_full_activity as activity
from general_jepa.ant_standard_activity_data import activity_bank_indices


def test_ranked_bank_preserves_stable_ties_and_deduplicates_clipped_commitments():
    scores = torch.arange(10, dtype=torch.float32)
    scores[1] = 0
    commands = np.zeros((10, 20, 2), dtype=np.float32)
    commands[:, :, 0] = np.linspace(-0.8, 0.8, 10)[:, None]
    commands[0, :10, 0] = 1.2
    commands[1, :10, 0] = 1.4
    chosen, pool, ranks = activity_bank_indices(scores, commands)
    assert pool == [0, 2, 3, 4, 5, 6, 7, 8, 9]
    assert ranks == [0, 1, 3, 7]
    assert chosen == [0, 2, 4, 8]


def test_candidate_scoring_uses_only_actual_future_tail_and_behavior_mixture():
    values = torch.tensor([[[[100.], [3.], [4.]], [[100.], [6.], [8.]]]])
    def rollout(state, actions, goal, *, checkpoint_forecast):
        return values[:, :, -actions.shape[-2]:]

    model = SimpleNamespace(rollout=rollout)
    goal = torch.zeros(1, 1)
    for horizon, expected in ((3, [25., 100.]), (1, [16., 64.])):
        actions = torch.zeros(2, horizon, 10)
        scores = activity.candidate_scores(model, None, actions, goal)
        torch.testing.assert_close(scores, torch.tensor(expected))
    observed = activity.mixed_probabilities(scores, 0, 384)
    reference = 0.7 * torch.softmax(-scores / 384, dim=0) + torch.tensor([0.25, 0.05])
    torch.testing.assert_close(observed, reference)


def test_actual_block_protocol_keeps_partial_first_hit_and_uses_one_native_solve(monkeypatch):
    events = []
    issued = torch.arange(20, dtype=torch.float32).reshape(1, 2, 10)
    commands = np.full((1, 10, 2), 1.25, dtype=np.float32)

    class Environment:
        tick = 0
        is_actual = True
        np_random = np.random.default_rng(0)
        _distractor_controller = SimpleNamespace(rng=np.random.default_rng(1))

        def __deepcopy__(self, memo):
            clone = Environment()
            clone.tick = self.tick
            clone.is_actual = False
            return clone

        def step(self, command):
            self.tick += 1
            if self.is_actual:
                events.append(("execute", self.tick))
            return None, 0., self.tick >= 7, False, {}

        @property
        def unwrapped(self):
            return self

        @property
        def agent_position(self):
            return np.array([self.tick, 0])

        @property
        def distractor_positions(self):
            return np.array([[0, self.tick]])

        def _distance_to_target(self):
            return 15. if self.tick >= 7 else 20.

        def render(self):
            return np.full((224, 224, 3), self.tick, dtype=np.uint8)

        def close(self):
            pass

    class Policy:
        def __init__(self, model, timing, *, checkpoint_forecast):
            self.pending = None

        def reset(self, anchor, goal):
            self.public = SimpleNamespace(hidden=anchor.clone(), anchor=anchor)

        def issue(self, actions):
            events.append(("issue", int(actions[0, 0])))
            self.pending = SimpleNamespace(prediction=actions[:, :1])

        def submit(self, observed):
            events.append(("submit", int(observed[0, 0])))
            self.public = SimpleNamespace(hidden=observed.clone(), anchor=observed)
            self.pending = None

    class Planner:
        def __init__(self, *args, **kwargs):
            pass

        def solve(self, pixels, proprio, goal, raw, *, portfolio):
            assert portfolio == "activity_ranked"
            events.append(("solve", raw))
            return dict(actions=issued.numpy(), raw_actions=commands, scores=torch.tensor([1.]),
                        sampler_before=b"before", sampler_after=b"after", native_bank_actions=issued,
                        native_bank_costs=torch.tensor([1.]), record={})

    monkeypatch.setattr(activity, "AntHiddenPolicy", Policy)
    monkeypatch.setattr(activity, "NativePlanner", Planner)
    monkeypatch.setattr(activity, "_encode", lambda host, frames: torch.tensor(frames[:, 0, 0, :1]).float())
    env = Environment()
    initial = torch.from_numpy(env.render())
    setup = dict(pixels=initial, goal_pixels=initial, goal_xy=torch.zeros(2), rng="matched")
    model = SimpleNamespace()
    model.eval = lambda: model
    model.rollout = lambda root, actions, goal: torch.ones(1, 1, 2, 1)
    with torch.no_grad():
        track = activity._run_episode(model, SimpleNamespace(device=torch.device("cpu")), env, setup,
                                      0, 0, 12, "early", "sample", True, lambda env: "matched")
    assert events == [("solve", 0), ("issue", 0), ("execute", 1), ("execute", 2), ("execute", 3),
                      ("execute", 4), ("execute", 5), ("submit", 5), ("issue", 10),
                      ("execute", 6), ("execute", 7)]
    assert track["success"] and track["raw_steps"] == 7 and track["cost"] == 0
    assert track["initial_anchor"].item() == 0
    first, tail = track["blocks"]
    assert first["observed"].item() == first["hidden_after"].item() == 5
    assert tail["observed"] is None and tail["partial_observed"].item() == 7
    assert tail["partial_pixels"][0, 0, 0].item() == 7
    assert tail["actual_controls"].tolist() == [[1., 1.], [1., 1.]]
    decision, = track["decisions"]
    assert decision["probe_indices"].tolist() == [0] and decision["selected_probability"] == 1.
    assert decision["probe_observations"][:, :, 0].tolist() == [[5., 10.]]
    assert decision["probe_mse_by_block"].tolist() == [[16., 81.]]
