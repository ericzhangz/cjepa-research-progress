"""Causal real-receipt bridge and Costable adapter for the original Ant solver.

Only acknowledged five-control blocks update public activity state. Candidate
rollouts consume a query snapshot and never call Prepare/Advance. The default
cost is the original native JEPA criterion; the learned whole-activity readout
is an explicit, 23-block-only experimental scoring option. The explicit
first_arrival mode uses the pilot's trained root/first-hit head at any horizon
that fits the remaining real activity budget, with a public RGB-only goal.
Explicitly enabled matched arms share a history-aware query root, formed once
per request from the received token and its pre-reception ActivityState.
Goal-timing arms retain S in gain and omit direct goal input from Advance;
goal_at_query also omits it from gain until the shared query interface.
A designated receipt switches between matched rules at real arrivals only.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from learn_factual import BUDGET, HORIZON, MATCHED_ARMS, FactualPilot, matched_receipt_rule
from tension import ActivityPreparation, ActivityState


@dataclass(frozen=True)
class PlanningSnapshot:
    z: torch.Tensor
    goal: torch.Tensor
    raw_step: int
    public_version: int
    arm: str
    query_receptions: int
    receipt_index: int | None = None


class AntPlanningConsumer(nn.Module):
    """One existing FactualPilot/AntHost; original GradientSolver cost interface."""

    def __init__(self, pilot: FactualPilot, *, arm='full', score_mode='native_goal_cost', receipt_index=None):
        super().__init__()
        if score_mode not in ('native_goal_cost', 'activity_probability', 'first_arrival'):
            raise ValueError('Choose native_goal_cost, activity_probability, or first_arrival')
        if score_mode == 'first_arrival' and not callable(getattr(pilot, 'first_arrival_head', None)):
            raise ValueError('first_arrival requires the pilot\'s existing trained first_arrival_head')
        if arm not in ('full', 'no_prep', 'exact_late') + MATCHED_ARMS:
            raise ValueError('Choose full, no_prep, exact_late, or a matched arm before reset')
        if arm in MATCHED_ARMS and getattr(pilot, 'history_readout', None) is None:
            raise ValueError('Matched arms require the pilot\'s explicitly enabled history_readout')
        if receipt_index is not None and (arm not in MATCHED_ARMS or type(receipt_index) is not int
                                          or not 1 <= receipt_index <= BUDGET // 5):
            raise ValueError('receipt_index requires a matched arm and a real receipt in 1..70')
        self.pilot = pilot.eval().requires_grad_(False)
        self.arm = arm
        self.receipt_index = receipt_index
        self.score_mode = score_mode
        self.snapshot = None
        self.raw_step = 0
        self.public_version = 0
        self.real_receipts = []
        self.arrival_receptions = self.query_receptions = self.query_count = 0

    @property
    def host(self):
        return self.pilot.host

    @property
    def level(self):
        return self.host.model.level

    @torch.no_grad()
    def reset_activity(self, rgb, raw_proprio, goal_rgb, goal_raw_proprio=None):
        """Declare a goal and initialize raw0 without a fabricated action/body.

        first_arrival uses only the original 256D visual goal encoding. Legacy
        native/activity scores retain their genuine 384D RGB/proprio goal;
        missing goal proprio is an error rather than a zero-filled substitute.
        """
        if self.score_mode != 'first_arrival' and goal_raw_proprio is None:
            raise ValueError('native_goal_cost/activity_probability require actual goal_raw_proprio; none is invented')
        source = self.host.prepare_visual(rgb, raw_proprio)
        if self.score_mode == 'first_arrival':
            self.goal = self.host.encode_visual_goal(goal_rgb)
            expected = (len(source.base), 256)
        else:
            body = torch.as_tensor(goal_raw_proprio, device=self.host.device)
            if body.shape != (len(source.base), 27) or not bool(torch.isfinite(body).all()):
                raise ValueError('Actual goal proprio must be finite [B,27] native coordinates')
            self.goal = self.host.prepare_visual(goal_rgb, goal_raw_proprio).base
            expected = source.base.shape
        if self.goal.shape != expected or not bool(torch.isfinite(self.goal).all()):
            raise ValueError('Goal encoding does not match this activity batch and scoring mode')
        self.initial_source = source if self.arm == 'exact_late' else None
        self.current_source = source
        self.current_z = source.base
        self.activity_state = self.pilot.receiver.initial(len(source.base), self.host.device)
        if self.arm in MATCHED_ARMS:
            if not isinstance(self.activity_state, ActivityState):
                raise TypeError('Matched reception requires an ActivityState')
            self.current_prestate = self.activity_state
        self.raw_step, self.public_version = 0, 0
        self.real_receipts = []
        self.arrival_receptions = self.query_receptions = self.query_count = 0
        self.snapshot = None

    @torch.no_grad()
    def observe_executed_block(self, raw_actions, arrived_rgb, arrived_proprio, *, raw_step):
        """Acknowledge exactly five actual controls, then receive one real image.

        The caller supplies commands only after env.step has completed. Prepare
        is evaluated before the arriving RGB is encoded. No candidate argument
        exists, and each chronological block may be committed exactly once.
        """
        actions = torch.as_tensor(raw_actions, device=self.host.device, dtype=torch.float32)
        if actions.shape != (len(self.goal), 5, 8):
            raise ValueError('A real reception requires exactly [B,5,8] executed controls')
        if raw_step != self.raw_step+5 or raw_step > BUDGET:
            raise ValueError('Real receipts must advance the original raw clock by exactly five')
        packed = self.host.pack_actions(actions)
        remaining = self.goal.new_full((len(self.goal), 1), (BUDGET-raw_step)/BUDGET)
        if self.arm == 'full':
            prepared = self.pilot.receiver.prepare(self.activity_state,
                self.current_source.base[:, None], self.host.action_embedding(packed)[:, 0],
                self.goal, remaining)
        elif self.arm in MATCHED_ARMS:
            prestate = self.activity_state
            rule = matched_receipt_rule(self.arm, raw_step // 5, self.receipt_index)
            prepared = self.pilot.prepare_matched(prestate, self.current_source.base[:, None],
                packed, self.goal, remaining, rule)
            if not isinstance(prestate, ActivityState) or not isinstance(prepared, ActivityPreparation):
                raise TypeError('Matched Prepare must use ActivityState and return ActivityPreparation')
        source = self.host.prepare_visual(arrived_rgb, arrived_proprio)
        if self.arm == 'full':
            z, _ = self.host.read_visual(source, prepared.gain)
            self.activity_state = self.pilot.receiver.advance(self.activity_state, prepared, z)
            self.arrival_receptions += 1
        elif self.arm in MATCHED_ARMS:
            z, _ = self.host.read_visual(source, prepared.gain)
            self.activity_state = self.pilot.receiver.advance(prestate, prepared, z)
            self.current_prestate = prestate
            self.arrival_receptions += 1
        else:
            z = source.base
            if self.arm == 'exact_late':
                self.real_receipts.append((packed, source))
        self.current_source, self.current_z = source, z
        self.raw_step = int(raw_step)
        self.public_version += 1
        self.snapshot = None
        return z

    @torch.no_grad()
    def begin_query(self):
        """Freeze a read-only planning input; exact_late replays the same facts.

        Full and zero perform zero receptions at query time. Exact_late repeats
        exactly the existing reception program once per real recorded block,
        with the same old facts, controls, weights, goal and original clock.
        Matched arms read the selected previous or committed state once here,
        without replaying a receipt or exposing that state to individual candidates.
        """
        if self.arm == 'full':
            z, receptions = self.current_z, 0
        elif self.arm in MATCHED_ARMS:
            # No receipt exists at raw0: both arms start from the objective
            # base and initial state. Later queries share one history-aware
            # root before any candidate rollouts, without committing it.
            if self.raw_step == 0:
                z = self.current_source.base
            else:
                query_state = ({'committed_state': self.activity_state}
                               if getattr(self.pilot, 'matched_query_state', 'previous') == 'committed' else {})
                z = self.pilot.matched_query_root(self.current_z, self.current_prestate, **query_state)
            if z.shape != self.current_z.shape or z.device != self.current_z.device or z.dtype != self.current_z.dtype:
                raise ValueError('Matched query must preserve the native root shape, dtype and device')
            receptions = 0
        elif self.arm == 'no_prep':
            z, receptions = self.current_source.base, 0
        elif self.arm == 'exact_late':
            state = self.pilot.receiver.initial(len(self.goal), self.host.device)
            last, z = self.initial_source.base, self.initial_source.base
            for j, (packed, source) in enumerate(self.real_receipts, 1):
                remaining = self.goal.new_full((len(self.goal), 1), (BUDGET-5*j)/BUDGET)
                prep = self.pilot.receiver.prepare(state, last[:, None],
                    self.host.action_embedding(packed)[:, 0], self.goal, remaining)
                z, _ = self.host.read_visual(source, prep.gain)
                state = self.pilot.receiver.advance(state, prep, z)
                last = source.base
            receptions = len(self.real_receipts)
        self.query_count += 1
        self.query_receptions += receptions
        self.snapshot = PlanningSnapshot(z.clone(), self.goal.clone(), self.raw_step,
                                        self.public_version, self.arm, receptions, self.receipt_index)
        return self.snapshot

    def work_and_storage(self):
        """Actual cumulative work; late pays the full prefix per query request."""
        return dict(arm=self.arm, receipt_index=self.receipt_index, actual_fact_blocks=self.public_version,
                    arrival_receptions=self.arrival_receptions,
                    query_receptions=self.query_receptions, query_requests=self.query_count,
                    total_receptions=self.arrival_receptions+self.query_receptions,
                    retained_history_sources=len(self.real_receipts)+(self.initial_source is not None),
                    history_source_count_includes_current=self.arm == 'exact_late',
                    retained_distinct_source_objects=(len(self.real_receipts)+1 if self.arm == 'exact_late' else 1),
                    current_source_count=1)

    def get_latent_action_queue(self):
        return self.host.model.get_latent_action_queue()

    def rollout(self, info_dict, action_sequence, history_size=1):
        """Original solver signature, private rollout; retain action gradients."""
        snapshot = self.snapshot
        if snapshot is None or snapshot.public_version != self.public_version:
            raise RuntimeError('Call begin_query after the most recent real reception')
        if history_size != 1:
            raise ValueError('This adapter uses the original Ant planning one-frame context')
        if action_sequence.ndim != 4 or action_sequence.shape[-1] != 40 or action_sequence.shape[2] < 1:
            raise ValueError('Expected normalized candidates [B,S,H,40]')
        batch, samples, horizon = action_sequence.shape[:3]
        if batch != len(snapshot.z):
            raise ValueError('Candidates must share the current public activity batch')
        if self.score_mode == 'first_arrival' and snapshot.raw_step+5*horizon > BUDGET:
            raise ValueError('first_arrival horizon extends past the original activity deadline')
        actions = action_sequence.to(self.host.device).reshape(batch*samples, horizon, 40)
        z = snapshot.z[:, None].expand(-1, samples, -1).reshape(batch*samples, 384)
        trajectory = [z]
        for j in range(horizon):
            z, hidden = self.host.predict_hidden(z[:, None], actions[:, j:j+1],
                                                reference=bool(info_dict.get('reference', False)))
            trajectory.append(z)
        output = dict(info_dict)
        output['predicted_embed_0'] = torch.stack(trajectory, 1).reshape(batch, samples, horizon+1, 384)
        output['goal_embed_0'] = snapshot.goal[:, None, None]
        if self.score_mode == 'first_arrival':
            # The root is the same committed factual tensor for every candidate.
            # Only native predictions follow it; no candidate commits or resets.
            remaining = snapshot.z.new_full((batch, 1), (BUDGET-snapshot.raw_step)/BUDGET)
            arrival = self.pilot.first_arrival_head(output['predicted_embed_0'], snapshot.goal, remaining)
            if (arrival.log_survival.shape != (batch, samples, horizon+1)
                    or arrival.terminal_log_survival.shape != (batch, samples)):
                raise ValueError('first_arrival_head returned an incompatible root/forecast survival shape')
            output['first_arrival_log_survival'] = arrival.log_survival
            output['first_arrival_terminal_log_survival'] = arrival.terminal_log_survival
            output['first_arrival_expected_failure'] = arrival.terminal_log_survival.exp()
        if self.score_mode == 'activity_probability' and horizon == HORIZON:
            goals = snapshot.goal[:, None].expand(-1, samples, -1).reshape(batch*samples, 384)
            remaining = z.new_full((batch*samples, 1), (BUDGET-snapshot.raw_step)/BUDGET)
            output['activity_probability'] = self.pilot.scorer(
                torch.cat((hidden, goals, remaining), -1)).reshape(batch, samples)
        return output

    def get_cost(self, info_dict, action_candidates):
        if self.score_mode == 'activity_probability' and action_candidates.shape[2] != HORIZON:
            raise ValueError('Activity readout was trained only at 23 native blocks; shortened-horizon use is unsupported')
        result = self.rollout(info_dict, action_candidates)
        # Original GradientSolver caches these keys after its first get_cost.
        # They are public-root constants in its private per-solve dictionary,
        # never candidate endpoints and never a public-state commit.
        info_dict['embed_0'] = result['predicted_embed_0'][:, :, :1]
        info_dict['goal_embed_0'] = result['goal_embed_0']
        if self.score_mode == 'activity_probability':
            return 1-result['activity_probability']
        if self.score_mode == 'first_arrival':
            # Minimize the expected original 0/1 failure, not its logarithm.
            # This preserves attenuation of action gradients when the learned
            # root already assigns high probability to prior task completion.
            return result['first_arrival_expected_failure']
        # Exact author units, last-N convention and optional intermediate weight.
        return self.host.model.criterion(result)


def make_world_model_policy(consumer, solver, config, *, process, transform):
    """Use the original queue/denormalization; begin one snapshot per solve."""
    from stable_worldmodel.policy import WorldModelPolicy
    class ActivityPolicy(WorldModelPolicy):
        def get_action(self, info_dict, **kwargs):
            if len(self._action_buffer) == 0:
                consumer.begin_query()
            # The World also carries simulator-only XY/qpos and audit fields.
            # Policy/solver inputs are exactly the published pixel/proprio pair.
            allowed = ('pixels', 'proprio', 'goal') if consumer.score_mode == 'first_arrival' else (
                'pixels', 'proprio', 'goal', 'goal_proprio')
            public = {key: value.copy() if isinstance(value, np.ndarray) else value
                      for key, value in info_dict.items()
                      if key in allowed}
            return super().get_action(public, **kwargs)
    return ActivityPolicy(solver, config, process=process, transform=transform, eval_budget=BUDGET)


def _last_raw(info, key):
    value = np.asarray(info[key])
    if key in ('pixels', 'goal'):
        if value.ndim != 5 or value.dtype != np.uint8:
            raise ValueError('World bridge requires raw uint8 [B,T,H,W,3] images')
    elif value.ndim != 3:
        raise ValueError('World bridge requires raw proprio [B,T,27 or29]')
    value = value[:, -1]
    if key in ('proprio', 'goal_proprio'):
        if value.shape[-1] == 29:
            value = value[:, 2:]  # Same native qpos[2:] / qvel convention.
        if value.shape[-1] != 27:
            raise ValueError('Native Ant proprio must have27 coordinates')
    return value.copy()


class AntPlanningWorldStepper:
    """Explicit post-step hook absent from the author's World.step.

    Call reset_from_info after the World has its actual start and fixed goal.
    Then call this stepper's step(world) in place of world.step(). It preserves
    the original policy queue and literal envs.step call, acknowledging actions
    only after that call returns. As in World.evaluate, success is accumulated
    and automatic resets are disabled while the full350-step budget continues.
    It does not create an environment or solver.
    """

    def __init__(self, consumer):
        self.consumer = consumer
        self.pending = []
        self.completed_steps = 0
        self.cumulative_success = np.zeros(1, dtype=bool)

    def reset_from_info(self, info):
        if len(np.asarray(info['pixels'])) != 1:
            raise ValueError('The minimum World bridge supports one activity; asynchronous vector resets are not implemented')
        if self.consumer.score_mode == 'first_arrival':
            self.consumer.reset_activity(_last_raw(info, 'pixels'), _last_raw(info, 'proprio'),
                                         _last_raw(info, 'goal'))
        else:
            if 'goal_proprio' not in info:
                raise ValueError('Legacy native goal scores require actual public goal_proprio')
            self.consumer.reset_activity(_last_raw(info, 'pixels'), _last_raw(info, 'proprio'),
                                         _last_raw(info, 'goal'), _last_raw(info, 'goal_proprio'))
        self.pending, self.completed_steps = [], 0
        self.cumulative_success = np.zeros(1, dtype=bool)

    def step(self, world):
        if self.completed_steps >= BUDGET:
            raise RuntimeError('Original activity budget is exhausted')
        actions = world.policy.get_action(world.infos)
        # Same actual call and assignments as World.step; no pre-step commit.
        result = world.envs.step(actions)
        world.states, world.rewards, world.terminateds, world.truncateds, world.infos = result
        self.pending.append(np.asarray(actions, dtype=np.float32).copy())
        self.completed_steps += 1
        if len(self.pending) == 5:
            self.consumer.observe_executed_block(np.stack(self.pending, 1),
                _last_raw(world.infos, 'pixels'), _last_raw(world.infos, 'proprio'),
                raw_step=self.completed_steps)
            self.pending = []
        # Match World.evaluate: cumulative success, no automatic episode reset,
        # and keep stepping through the original350-control budget.
        self.cumulative_success |= np.asarray(world.terminateds, dtype=bool)
        world.envs.unwrapped._autoreset_envs = np.zeros((len(self.cumulative_success),))
        return result
