"""Use the native Ant optimizer with the hidden continuation state as its root."""

import torch


def preparation_goal(state, goal, timing):
    """Supply a goal-neutral anchor token with the same shape and block budget."""
    if timing not in {"early", "late"}:
        raise ValueError("Expected early or late activity-goal access")
    return goal if timing == "early" else state.anchor


class AntHiddenPolicy:
    def __init__(self, model, timing="early", *, checkpoint_forecast=False):
        if timing not in {"early", "late"}:
            raise ValueError("Expected early or late activity-goal access")
        self.model = model
        self.level = model.host.model.level
        self.timing = timing
        self.checkpoint_forecast = checkpoint_forecast
        self.public = None
        self.goal = None
        self.pending = None

    @torch.no_grad()
    def reset(self, anchor, goal):
        if anchor.shape != goal.shape:
            raise ValueError("AntMaze requires the same full native shape for fact and goal")
        if self.model.mechanism in {"dual", "event"}:
            self.public = self.model.initial(anchor, goal)
        else:
            self.public = self.model.initial(anchor)
        self.goal = goal
        self.pending = None

    @torch.no_grad()
    def issue(self, action):
        if self.public is None or self.pending is not None:
            raise RuntimeError("Expected a public root and no uncommitted action")
        active_goal = preparation_goal(self.public, self.goal, self.timing)
        self.pending = self.model.prior(self.public, action, active_goal)

    @torch.no_grad()
    def submit(self, observed):
        if self.pending is None:
            raise RuntimeError("A new fact must belong to an issued native action block")
        self.public = self.model.receive(self.pending, observed)
        self.pending = None

    def get_latent_action_queue(self):
        return self.model.host.model.get_latent_action_queue()

    def rollout(self, info_dict, action_candidates):
        if self.public is None or self.pending is not None:
            raise RuntimeError("Planning needs a committed public root")
        forecast_options = {"checkpoint_forecast": True} if self.checkpoint_forecast else {}
        predicted = self.model.rollout(self.public, action_candidates, self.goal, **forecast_options)
        root = self.public.anchor[:, None, None].expand(-1, predicted.shape[1], 1, -1)
        return dict(info_dict, predicted_embed_0=torch.cat((root, predicted), dim=2),
                    goal_embed_0=self.goal[:, None, None])

    def get_cost(self, info_dict, action_candidates):
        rollout = self.rollout(info_dict, action_candidates)
        # These keys are native solver cache entries for this root.
        info_dict["embed_0"] = rollout["predicted_embed_0"][:, :, :1]
        info_dict["goal_embed_0"] = rollout["goal_embed_0"]
        return self.model.host.model.criterion(rollout)
