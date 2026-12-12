"""Full factual FourRoom activities with one native candidate solve per decision."""

from __future__ import annotations

from copy import deepcopy
import time

import cloudpickle
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.ant_hidden_policy import AntHiddenPolicy
from general_jepa.ant_standard_activity_data import NativePlanner, encode
from general_jepa.fourroom_activity_tree_data import COMMIT, DEADLINE, STRIDE, controls, image, setup_original_world


def candidate_scores(model, state, candidates, goal, *, checkpoint_forecast=False):
    """The released physical score discards the factual root and uses up to two future blocks."""
    trajectory = model.rollout(state, candidates[None], goal, checkpoint_forecast=checkpoint_forecast)[0]
    return _score_paths(trajectory, goal)


def _score_paths(trajectory, goal):
    return (trajectory[..., -2:, :] - goal.detach()).square().sum((-1, -2))


def mixed_probabilities(scores, native_index, temperature):
    if scores.ndim not in (1, 2) or not 0 <= native_index < scores.shape[-1] or temperature <= 0:
        raise ValueError("Expected nonempty candidate scores, a native index and positive temperature")
    probabilities = 0.7 * torch.softmax(-scores / temperature, dim=-1) + 0.1 / scores.shape[-1]
    native = torch.arange(scores.shape[-1], device=scores.device) == native_index
    return probabilities + 0.2 * native.to(scores.dtype)


def make_setup(frozen_host, payload, source):
    """Archive the initialized physical environment so matched episodes begin at the same facts."""
    from runs.prbd_fourroom_preflight_20261202.collect import rng_record

    world, _ = setup_original_world(frozen_host, payload, source)
    env = None
    try:
        env = deepcopy(world.envs.unwrapped.envs[0].unwrapped)
        goal_pixels = np.asarray(world.infos["goal"]).reshape(-1, 224, 224, 3)[0].copy()
        return dict(source=source, env_bytes=cloudpickle.dumps(env), pixels=torch.from_numpy(image(env)),
                    goal_pixels=torch.from_numpy(goal_pixels),
                    goal_xy=env.unwrapped.target_position.detach().cpu().clone(), rng=rng_record(env))
    finally:
        if env is not None:
            env.close()
        world.close()


def require_independent_hosts(model, frozen_host):
    if any(parameter.requires_grad for parameter in frozen_host.parameters()) or frozen_host.training:
        raise ValueError("Candidate generation requires the entirely frozen published host")
    if model is None:
        return
    frozen_storage = {(value.device, value.untyped_storage().data_ptr())
                      for value in (*frozen_host.parameters(), *frozen_host.buffers()) if value.numel()}
    if any((value.device, value.untyped_storage().data_ptr()) in frozen_storage
           for value in (*model.parameters(), *model.buffers()) if value.numel()):
        raise ValueError("The learned model and published candidate generator share tensor storage")


def _encode(host, frames):
    return encode(host, frames, visual_layout="native_contiguous")


def _commit_block(env, policy, host, anchor, packed, commands, raw_start):
    from runs.prbd_fourroom_preflight_20261202.collect import advance

    began = time.perf_counter()
    action = packed[None].to(host.device)
    if policy is not None:
        policy.issue(action)
        issued_prediction = policy.pending.prediction[0].detach().cpu()
    else:
        issued_prediction = host.predict(anchor[:, None].to(host.device), action[:, None])[0].cpu()
    issue_seconds = time.perf_counter() - began

    xy, distractors, distances, hits = [], [], [], []
    for command in commands:
        position, moving, distance, hit = advance(env, command)
        xy.append(position)
        distractors.append(moving)
        distances.append(distance)
        hits.append(hit)
        if hit:
            break
    consumed = len(hits)
    if not 0 < consumed <= STRIDE or (consumed < STRIDE and not hits[-1]):
        raise AssertionError("Only actual terminal success can interrupt an issued action block")
    rgb = image(env)
    actual = _encode(host, rgb[None])[0]
    submit_seconds = 0.0
    hidden_after = None
    if policy is not None:
        if consumed == STRIDE:
            began = time.perf_counter()
            observed = actual[None].to(host.device)
            policy.submit(observed)
            if policy.pending is not None or not torch.equal(policy.public.anchor, observed):
                raise AssertionError("A complete actual observation must commit exactly")
            hidden_after = policy.public.hidden[0].detach().cpu()
            submit_seconds = time.perf_counter() - began
        else:
            # A raw-step terminal frame is real, but cannot supervise the prediction
            # for the unexecuted end of this issued five-step block.
            policy.pending = None
    return dict(action=packed.clone(), raw_start=raw_start, raw_end=raw_start + consumed,
                observed=actual if consumed == STRIDE else None,
                partial_observed=actual if consumed < STRIDE else None,
                partial_pixels=torch.from_numpy(rgb) if consumed < STRIDE else None,
                issued_prediction=issued_prediction, hidden_after=hidden_after,
                issued_controls=torch.from_numpy(commands.copy()),
                commanded_controls=torch.from_numpy(commands[:consumed].copy()),
                actual_controls=torch.from_numpy(np.clip(commands[:consumed], -1, 1)),
                xy=torch.as_tensor(np.asarray(xy)), distractors=torch.as_tensor(np.asarray(distractors)),
                distances=torch.as_tensor(np.asarray(distances)),
                success=torch.as_tensor(hits, dtype=torch.bool), issue_seconds=issue_seconds,
                submit_seconds=submit_seconds), rgb


def _physical_probes(copies, indices, selected, commands, host, actual_blocks, actual_frames):
    probe_observations, probe_distances = [], []
    for replica, index in zip(copies, indices):
        trace = controls(replica, commands[index])
        if index == selected:
            for field in ("xy", "distractors"):
                actual = torch.cat([block[field] for block in actual_blocks]).numpy()
                np.testing.assert_array_equal(trace[field][:len(actual)], actual)
            if actual_frames:
                np.testing.assert_array_equal(trace["pixels"][:len(actual_frames)], np.stack(actual_frames))
        truth = _encode(host, trace["pixels"])
        probe_observations.append(truth)
        probe_distances.append(torch.from_numpy(trace["distance"]))
    return torch.stack(probe_observations), torch.stack(probe_distances)


def _ranked_menu(planner, pixels, goal, raw, cache):
    """Reuse only an identical released-model solve, including its input and output RNG."""
    start = time.perf_counter()
    if cache is not None:
        if planner.model is not planner.host.model or not planner.fourroom:
            raise ValueError("A learned solver may not share a candidate bank")
        key = (planner.host, raw, pixels.tobytes(), goal["pixels"].tobytes(),
               goal["xy"].tobytes(), planner.rng_state().cpu().numpy().tobytes())
        if key in cache:
            menu, seconds = cache[key]
            planner.set_rng_state(menu["sampler_after"])
            return menu, True, seconds
    with torch.enable_grad():
        menu = planner.solve(pixels, None, goal, raw, portfolio="activity_ranked")
    seconds = time.perf_counter() - start
    if cache is not None:
        cache[key] = menu, seconds
    return menu, False, seconds


@torch.no_grad()
def collect_episode(model, frozen_host, payload, source, repeat, sampling_seed, *, timing="early",
                    setup_snapshot=None, selection="sample", collect_probes=True, initial_hidden_delta=None,
                    intervention_raw=0, frozen_menu_cache=None):
    """Collect actual behavior under fixed parameters. The direct optimizer is evaluation-only."""
    from runs.prbd_fourroom_preflight_20261202.collect import rng_record

    if selection not in {"sample", "hard", "direct_native"} or (model is None and selection == "sample"):
        raise ValueError("Sampling requires a learned model; a published controller uses hard selection")
    if timing not in {"early", "late"}:
        raise ValueError("Expected early or late goal input")
    if selection == "direct_native" and frozen_menu_cache is not None:
        raise ValueError("A direct solver requires its own full evaluation")
    require_independent_hosts(model, frozen_host)
    with sdpa_kernel(SDPBackend.MATH):
        setup = make_setup(frozen_host, payload, source) if setup_snapshot is None else setup_snapshot
        if setup["source"] != source:
            raise ValueError("The matched physical snapshot belongs to a different task")
        env = cloudpickle.loads(setup["env_bytes"])
        trainable = ([parameter for parameter in model.parameters() if parameter.requires_grad]
                     if selection == "direct_native" and model is not None else [])
        try:
            # Native GradientSolver calls backward through its cost. In this
            # evaluation the only differentiated solver variable is the action.
            for parameter in trainable:
                parameter.requires_grad_(False)
            return _run_episode(model, frozen_host, env, setup, source, repeat, sampling_seed,
                                timing, selection, collect_probes, rng_record, initial_hidden_delta,
                                intervention_raw, frozen_menu_cache)
        finally:
            for parameter in trainable:
                parameter.requires_grad_(True)
            env.close()


def _run_episode(model, host, env, setup, source, repeat, sampling_seed, timing, selection,
                 collect_probes, rng_record, initial_hidden_delta=None, intervention_raw=0,
                 frozen_menu_cache=None):
    started = time.perf_counter()
    pixels = setup["pixels"].numpy()
    goal = dict(pixels=setup["goal_pixels"].numpy(), xy=setup["goal_xy"].numpy())
    np.testing.assert_array_equal(image(env), pixels)
    if rng_record(env) != setup["rng"]:
        raise AssertionError("Physical episode did not restore its matched initial RNG")
    initial_anchor = _encode(host, pixels[None])
    anchor = initial_anchor
    target = _encode(host, goal["pixels"][None])
    target_device = target.to(host.device)
    policy = (None if model is None else
              AntHiddenPolicy(model.eval(), timing=timing, checkpoint_forecast=selection == "direct_native"))
    if policy is not None:
        policy.reset(anchor.to(host.device), target_device)
        if initial_hidden_delta is not None and intervention_raw == 0:
            from dataclasses import replace

            delta = initial_hidden_delta.to(policy.public.hidden)
            if delta.shape != policy.public.hidden.shape or not bool(delta.isfinite().all()):
                raise ValueError("Expected a finite initial hidden intervention matching the public state")
            policy.public = replace(policy.public, hidden=policy.public.hidden + delta)
    elif initial_hidden_delta is not None:
        raise ValueError("An initial hidden intervention requires a model")
    planner = NativePlanner(host, model=policy if selection == "direct_native" else None,
                            seed=42 + source, budget="fourroom_author_default")
    generator = torch.Generator(device="cpu").manual_seed(sampling_seed)
    decisions, blocks = [], []
    raw, success = 0, False
    while raw < DEADLINE and not success:
        response_started = time.perf_counter()
        rng_before = rng_record(env)
        root = None if policy is None else policy.public
        if root is not None:
            rooted_hidden, rooted_anchor = root.hidden.clone(), root.anchor.clone()
        menu, reused, full_time = _ranked_menu(planner, pixels, goal, raw, frozen_menu_cache)
        planner_seconds = time.perf_counter() - response_started
        candidates = torch.from_numpy(menu["actions"])
        native_scores = menu["scores"]
        scoring_started = time.perf_counter()
        predictions = None
        if policy is None:
            predictions = menu["native_predictions"]
            scores = native_scores
        elif selection == "direct_native":
            scores = native_scores
        else:
            predictions = model.rollout(root, candidates[None].to(host.device), target_device)[0]
            scores = _score_paths(predictions, target_device)
        temperature = min(2, candidates.shape[1]) * target.shape[-1]
        probabilities = mixed_probabilities(scores, 0, temperature).cpu()
        scores = scores.detach().cpu()
        candidate_seconds = time.perf_counter() - scoring_started
        if (root is not None and (policy.public is not root or policy.pending is not None
                                  or not torch.equal(root.hidden, rooted_hidden)
                                  or not torch.equal(root.anchor, rooted_anchor))):
            raise AssertionError("Private candidate evaluation changed the public interaction state")
        if rng_record(env) != rng_before:
            raise AssertionError("The candidate planner changed the actual physical randomness")
        sampling_before = generator.get_state()
        if selection == "sample":
            selected = int(torch.multinomial(probabilities, 1, generator=generator))
            behavior = probabilities
        else:
            # A direct solve chooses its own stable first optimized entry. The
            # measured published score selects the same first entry for model=None.
            selected = 0 if selection == "direct_native" else int(scores.argmin())
            behavior = torch.nn.functional.one_hot(torch.tensor(selected), len(scores)).to(scores)
        response_seconds = time.perf_counter() - response_started
        probe_ids = sorted({0, selected}) if collect_probes else []
        clones = [deepcopy(env) for _ in probe_ids]
        actual_start = len(blocks)
        decision_raw = raw
        commands = menu["raw_actions"]
        actual_frames = []
        try:
            for i in range(min(COMMIT, candidates.shape[1], (DEADLINE - raw) // STRIDE)):
                block, pixels = _commit_block(env, policy, host, anchor, candidates[selected, i],
                                              commands[selected, i * STRIDE:(i + 1) * STRIDE], raw)
                blocks.append(block)
                if block["observed"] is not None:
                    actual_frames.append(pixels)
                    anchor = block["observed"][None]
                raw = block["raw_end"]
                success = bool(block["success"][-1])
                if initial_hidden_delta is not None and raw == intervention_raw and block["observed"] is not None:
                    from dataclasses import replace

                    delta = initial_hidden_delta.to(policy.public.hidden)
                    if delta.shape != policy.public.hidden.shape or not bool(delta.isfinite().all()):
                        raise ValueError("Expected a finite hidden intervention matching the public state")
                    policy.public = replace(policy.public, hidden=policy.public.hidden + delta)
                if success:
                    break
            probe_started = time.perf_counter()
            if probe_ids:
                probe_observations, probe_distances = _physical_probes(
                    clones, probe_ids, selected, commands, host, blocks[actual_start:], actual_frames)
                if predictions is None:  # Direct optimizer diagnostics use the saved pre-decision root.
                    probe_predictions = model.rollout(root, candidates[None, probe_ids].to(host.device), target_device)[0].cpu()
                else:
                    probe_predictions = predictions[probe_ids].cpu()
            else:
                probe_observations = target.new_empty((0, candidates.shape[1], target.shape[-1]))
                probe_predictions = torch.empty_like(probe_observations)
                probe_distances = target.new_empty((0, candidates.shape[1] * STRIDE))
            probe_seconds = time.perf_counter() - probe_started
        finally:
            for replica in clones:
                replica.close()
        decisions.append(dict(block_index=actual_start, raw_start=decision_raw, raw_end=raw,
                              candidates=candidates, candidate_commands=torch.from_numpy(commands),
                              native_index=0, selected_index=selected, probabilities=behavior,
                              mixed_probabilities=probabilities, selected_probability=float(behavior[selected]),
                              scores=scores, native_scores=native_scores, temperature=temperature,
                              probe_indices=torch.tensor(probe_ids, dtype=torch.long),
                              probe_observations=probe_observations, probe_distances=probe_distances,
                              probe_predictions=probe_predictions,
                              probe_mse_by_block=(probe_predictions - probe_observations).square().mean(-1),
                              probe_true_scores=_score_paths(probe_observations, target),
                              planner_sampler_before=menu["sampler_before"], planner_sampler_after=menu["sampler_after"],
                              sampling_before=sampling_before, sampling_after=generator.get_state(),
                              native_bank_actions=menu["native_bank_actions"], native_bank_costs=menu["native_bank_costs"],
                              native_record=menu["record"], environment_rng_before=rng_before,
                              planner_reused=reused, original_solve_seconds=full_time,
                              chosen_first_prediction=(None if predictions is None else predictions[selected, 0].cpu()),
                              response_seconds=response_seconds, planner_seconds=planner_seconds,
                              candidate_seconds=candidate_seconds, probe_seconds=probe_seconds))
    if raw != DEADLINE and not success:
        raise AssertionError("An unsuccessful episode must reach the original activity deadline")
    return dict(source=source, repeat=repeat, sampling_seed=sampling_seed, selection=selection, timing=timing,
                initial_anchor=initial_anchor[0], goal=target[0], setup_snapshot=setup,
                blocks=blocks, decisions=decisions, success=success, cost=float(not success),
                first_hit_raw=raw if success else -1, raw_steps=raw, planner_seed=42 + source,
                planner_warm_start=False, seconds=time.perf_counter() - started)
