"""Released evaluation episodes and native planning budgets for Stage 3."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np

from runs.prbd_fourroom_preflight_20261202.collect import (
    ASSET as FOURROOM_PANEL,
    CODE as FOURROOM_RUNTIME,
    array,
    configuration,
    image,
    load_pack,
    restore_task,
)


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runs/prbd_lewm_tension_20261130"
PUSHT_PANEL = ROOT / "general_jepa/assets/pusht_val_32.npz"
PUSHT_MANIFEST = PUSHT_PANEL.with_name("pusht_val_32_manifest.json")
PUSHT_ENV = RUNTIME / "activity_jepa_convex_pusht_20261205/pusht_mini/run_evaluation.py"


@dataclass(frozen=True)
class Stage3Spec:
    raw_budget: int
    observation_interval: int
    replan_intervals: tuple[int, ...]
    horizon: int
    candidates: int
    iterations: int
    elites: int | None
    seed: int
    native_cost_last_n: int
    optimizer: str
    learning_rate: float | None
    native_warm_start: bool

    def planning_horizon(self, raw_step: int, interval: int) -> int:
        if not 0 <= raw_step < self.raw_budget or interval not in self.replan_intervals:
            raise ValueError("Planning call is outside the evaluation budget or legal intervals")
        if self.optimizer == "cem":
            return self.horizon
        return _fourroom_schedule()(
            configured_horizon=self.horizon, replanning_interval=interval,
            steps_taken=raw_step, eval_budget=self.raw_budget,
        )


@lru_cache(maxsize=1)
def _fourroom_schedule():
    path = FOURROOM_RUNTIME / "stable_worldmodel/solver/solver.py"
    spec = importlib.util.spec_from_file_location("_stage3_native_horizon", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_planning_horizon


@lru_cache(maxsize=1)
def _fourroom_spec():
    from omegaconf import OmegaConf

    path, kwargs = configuration(FOURROOM_RUNTIME)
    cfg = OmegaConf.load(path)
    plan, solver = cfg.plan_config, cfg.solver
    if (solver._target_ != "stable_worldmodel.solver.GradientSolver"
            or solver.optimizer_kwargs.lr != 0.1 or solver.action_noise != 0
            or plan.action_block != 5):
        raise ValueError("FourRoom's released optimization contract changed")
    spec = Stage3Spec(
        raw_budget=int(cfg.eval.eval_budget), observation_interval=int(plan.action_block),
        replan_intervals=(int(plan.receding_horizon * plan.action_block),),
        horizon=int(plan.horizon), candidates=int(solver.num_samples), iterations=int(solver.n_steps),
        elites=None, seed=int(cfg.seed), native_cost_last_n=int(plan.cost_last_n),
        optimizer="adamw", learning_rate=float(solver.optimizer_kwargs.lr), native_warm_start=False,
    )
    return spec, kwargs, path


def load_panel(task: str) -> tuple[Stage3Spec, list[dict], dict]:
    if task == "pusht":
        from .diagnostic_baseline import load_panel as load_pusht

        cases, manifest = load_pusht(PUSHT_PANEL, PUSHT_MANIFEST)
        source_ids = manifest["source_episodes"]
        if len(cases) != 32 or len(source_ids) != len(cases):
            raise ValueError("Expected all fixed PushT evaluation cases with source labels")
        for case, source in zip(cases, source_ids, strict=True):
            case["source_episode"] = int(source)
        return Stage3Spec(50, 5, (5, 15, 25), 5, 128, 15, 13, 0, 1, "cem", None, True), cases, {
            "panel": str(PUSHT_PANEL), **manifest,
            "continuation": "PushT single-environment API reports success and permits continued steps",
        }
    if task == "fourroom":
        spec, _, config = _fourroom_spec()
        payload = load_pack(FOURROOM_PANEL)
        metadata = payload["task_info"]["tasks"]
        if len(payload["data"]) != 50 or len(metadata) != 50:
            raise ValueError("Expected all 50 tasks from the complete FourRoom release")
        cases = [
            dict(episode=index, source_episode=index, data=data, metadata=meta)
            for index, (data, meta) in enumerate(zip(payload["data"], metadata, strict=True))
        ]
        return spec, cases, {
            "panel": str(FOURROOM_PANEL), "published_eval_config": str(config),
            "episode_count": len(cases), "published_goal": "raw75 observation",
            "published_history_size": 1, "diagnostic_history_size": 3,
            "continuation": "keep fixed goal and disable early stop after restoring released task",
            "statistical_limitation": "task IDs 0–15 were used for development protocol checks, not adapter fitting",
        }
    raise ValueError(f"Unknown Stage 3 task {task}")


@lru_cache(maxsize=1)
def _pusht_episode_code():
    for name, value in (
        ("SDL_VIDEODRIVER", "dummy"), ("SDL_AUDIODRIVER", "dummy"),
        ("PYGAME_HIDE_SUPPORT_PROMPT", "1"), ("QT_QPA_PLATFORM", "offscreen"),
    ):
        os.environ.setdefault(name, value)
    sys.path.insert(0, str(PUSHT_ENV.parent))
    try:
        native = import_module("run_evaluation")
        return native, native.load_environment_class()
    finally:
        sys.path.remove(str(PUSHT_ENV.parent))


class Stage3Episode:
    def __init__(self, env, goal_rgb, initial_rgb, success, *, clip_action=False,
                 report_goal_termination=True):
        self.env = env
        self.goal_rgb = goal_rgb
        self.initial_rgb = initial_rgb
        self.action_low = np.asarray(env.action_space.low, dtype=np.float32).copy()
        self.action_high = np.asarray(env.action_space.high, dtype=np.float32).copy()
        self.clip_action = clip_action
        self.report_goal_termination = report_goal_termination
        self._success = success
        self.initial_success = bool(success())

    def state(self) -> np.ndarray:
        """Raw evaluator-only observation state."""
        return array(self.env.unwrapped._get_obs()).copy()

    def observe(self) -> np.ndarray:
        return image(self.env.render())

    def applied(self, action) -> np.ndarray:
        command = np.asarray(action, dtype=np.float32)
        if command.shape != self.action_low.shape or not np.isfinite(command).all():
            raise ValueError(f"Invalid raw action with shape {command.shape}")
        if self.clip_action:
            return np.clip(command, self.action_low, self.action_high)
        return command

    def step(self, action) -> bool:
        _, _, terminated, truncated, _ = self.env.step(self.applied(action))
        hit = bool(self._success())
        if truncated or bool(terminated) != (hit and self.report_goal_termination):
            raise RuntimeError("Environment termination disagrees with fixed-goal continuation")
        return hit


@contextmanager
def open_episode(task: str, case: dict):
    if task == "pusht":
        native, pusht = _pusht_episode_code()
        env, initial = native.reset_task(pusht, case)
        try:
            goal = image(case["rgb"][-1])
            yield Stage3Episode(
                env, goal, initial,
                lambda: native.success_record(env, case["state"][25], env._get_obs())["success"],
            )
        finally:
            env.close()
        return
    if task == "fourroom":
        for path in (FOURROOM_RUNTIME / "h_jepa", FOURROOM_RUNTIME):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        _, kwargs, _ = _fourroom_spec()
        data = case["data"]
        task_data = dict(data, distractor_xy=array(data["distractor_xy"])[:1].copy())
        env, _ = restore_task(task_data, kwargs, case["metadata"])
        try:
            base = env.unwrapped
            base.terminate_on_goal = False
            goal = image(data["pixels"][-1])
            yield Stage3Episode(env, goal, image(env.render()),
                                lambda: base._distance_to_target() < 16.0,
                                clip_action=True, report_goal_termination=False)
        finally:
            env.close()
        return
    raise ValueError(f"Unknown Stage 3 task {task}")
