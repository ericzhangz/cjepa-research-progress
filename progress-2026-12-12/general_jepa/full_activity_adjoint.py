"""Exact full-activity credit with one local computation graph at a time."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import torch
from torch import Tensor

from general_jepa.ant_hidden_policy import preparation_goal
from general_jepa.fourroom_full_activity import candidate_scores, mixed_probabilities
from general_jepa.stateful_jepa import HiddenState


@dataclass
class TrajectoryCredit:
    activity: list[Tensor]
    grounding: list[Tensor]
    activity_loss: float = 0.0
    factual_squared_error: float = 0.0
    candidate_squared_error: float = 0.0


def _trainable(model):
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not parameters or any(not bool(p.isfinite().all()) for p in parameters.values()):
        raise ValueError("Full-activity credit requires finite trainable parameters")
    return parameters


def _empty_credit(parameters):
    return TrajectoryCredit([torch.zeros_like(p) for p in parameters], [torch.zeros_like(p) for p in parameters])


def _check_episode(episode):
    blocks, decisions = episode["blocks"], episode["decisions"]
    indices = [int(decision["block_index"]) for decision in decisions]
    if not blocks or not indices or indices[0] != 0 or indices != sorted(set(indices)) or indices[-1] >= len(blocks):
        raise ValueError("Expected nonempty physical blocks and strictly ordered decisions beginning at block zero")
    if any(block["observed"] is None for block in blocks[:-1]):
        raise ValueError("Only the final partial block may lack a full-block observation")
    if float(episode["cost"]) != float(not episode["success"]):
        raise ValueError("Episode activity cost must be the recorded binary failure")
    for k, decision in enumerate(decisions):
        candidates = decision["candidates"]
        selected = int(decision["selected_index"])
        native_index = int(decision["native_index"])
        if candidates.ndim != 3 or not all(0 <= i < len(candidates) for i in (selected, native_index)):
            raise ValueError("Decision actions must have shape [C,H,A] and valid native and selected indices")
        start = indices[k]
        end = indices[k + 1] if k + 1 < len(indices) else len(blocks)
        issued = torch.stack([block["action"] for block in blocks[start:end]])
        if len(issued) > min(2, candidates.shape[1]) or not torch.equal(issued, candidates[selected, :len(issued)]):
            raise ValueError("Physical issuance must match the selected candidate's recorded commitment")
        probes = decision["probe_indices"]
        targets = decision["probe_observations"]
        if (probes.ndim != 1 or probes.dtype != torch.long or len(probes) != len(set(probes.tolist()))
                or any(i not in (selected, native_index) for i in probes.tolist())
                or targets.shape != (len(probes), candidates.shape[1], episode["goal"].numel())):
            raise ValueError("Expected at most one full physical probe per distinct native or sampled candidate")


def leave_one_out(episodes):
    """One unnormalized signed cost advantage per independent episode."""
    by_source = defaultdict(list)
    for i, episode in enumerate(episodes):
        by_source[episode["source"]].append(i)
    result = [0.0] * len(episodes)
    for group in by_source.values():
        repeats = [episodes[i] for i in group]
        if len(repeats) != 4 or len({episode["repeat"] for episode in repeats}) != 4:
            raise ValueError("Each fitted source needs four independent recorded repeats")
        first = repeats[0]
        if any(not torch.equal(episode[key], first[key]) for episode in repeats[1:]
               for key in ("initial_anchor", "goal")):
            raise ValueError("Leave-one-out repeats must share the source's initial fact and goal")
        seeds = [episode.get("sampling_seed") for episode in repeats]
        if any(seed is not None for seed in seeds) and (None in seeds or len(set(seeds)) != 4):
            raise ValueError("Leave-one-out repeats must use distinct recorded sampling RNG seeds")
        costs = [float(episode["cost"]) for episode in repeats]
        for i, cost in zip(group, costs, strict=True):
            result[i] = cost - (sum(costs) - cost) / 3
    return result


def _target_counts(episodes):
    factual = sum(block["observed"] is not None for episode in episodes for block in episode["blocks"])
    candidate = sum(decision["probe_observations"].shape[0] * decision["probe_observations"].shape[1]
                    for episode in episodes for decision in episode["decisions"])
    return factual, candidate


def logged_clock_objective(model, episodes, *, recompute=True):
    """Full trajectory change of measure on recorded, fully supported FourRoom menus.

    Every active row has its own real history. Checkpoint only activations, never
    the conditioning state or the action probabilities as graph constants.
    """
    from torch.utils.checkpoint import checkpoint
    from general_jepa.fourroom_full_activity import _score_paths
    from general_jepa.stateful_jepa import DualClockState

    if model.mechanism != "dual" or not episodes:
        raise ValueError("Expected a nonempty batch for the two-tick native predictor")
    choices = defaultdict(list)
    for i, ep in enumerate(episodes):
        _check_episode(ep)
        if ep["selection"] != "sample" or ep["timing"] != "early":
            raise ValueError("Full likelihood ratios require the recorded sampling protocol")
        for d in ep["decisions"]:
            menu, mu = d["candidates"], d["probabilities"]
            if (d["native_index"] != 0 or mu.shape != (len(menu),) or not (mu > 0).all()
                    or abs(float(mu.sum()) - 1.) > 1e-5
                    or d["temperature"] != min(2, menu.size(1))*ep["goal"].numel()):
                raise ValueError("Invalid support or scoring clock in recorded menu")
            choices[d["block_index"]].append((i, d))

    def stack(rows, field):
        return _like(torch.stack([r[field] for r in rows]), model.roles)

    def transition(h, z, a, g, y, ticks):
        pending = model.prior(DualClockState(h, z, ticks), a, g)
        state = model.receive(pending, y)
        if state.anchor is not y or state.ticks != ticks + 2:
            raise AssertionError("Expected unchanged observed anchor and two actual ticks")
        return state.hidden, pending.prediction

    goal = stack(episodes, "goal")
    anchor = stack(episodes, "initial_anchor")
    root = model.initial(anchor, goal)
    h = root.hidden
    initial = h
    log_ratio = goal.new_zeros(len(episodes), dtype=torch.float64)
    actual_error = probe_error = goal.new_zeros(())
    check = []
    use_ckpt = recompute and torch.is_grad_enabled()
    for t in range(max(len(ep["blocks"]) for ep in episodes)):
        if t in choices:
            ids, batch = zip(*choices[t])
            idx = torch.tensor(ids, device=h.device)
            menus = stack(batch, "candidates")
            roots = DualClockState(h[idx], anchor[idx], 1+2*t)
            predicted = model.rollout(roots, menus, goal[idx], checkpoint_forecast=use_ckpt)
            scores = _score_paths(predicted, goal[idx, None, None])
            probs = mixed_probabilities(scores, 0, batch[0]["temperature"]).double()
            mu = torch.stack([d["probabilities"] for d in batch]).to(probs)
            selected = torch.tensor([d["selected_index"] for d in batch], device=h.device)[:, None]
            change = (probs/probs.sum(-1, keepdim=True)).gather(1, selected).log()
            change = change - (mu/mu.sum(-1, keepdim=True)).gather(1, selected).log()
            log_ratio = log_ratio.index_add(0, idx, change.flatten())
            targets = torch.cat([d["probe_observations"] for d in batch]).to(predicted)
            if len(targets):
                rows = [i for i,d in enumerate(batch) for _ in d["probe_indices"]]
                cols = torch.cat([d["probe_indices"] for d in batch]).to(h.device)
                delta = predicted[rows, cols] - targets
                probe_error = probe_error + delta.square().mean(-1).sum()
            check.append(torch.isfinite(scores.detach()).all())

        valid = [(i, ep["blocks"][t]) for i, ep in enumerate(episodes)
                 if t < len(ep["blocks"]) and ep["blocks"][t]["observed"] is not None]
        if not valid:
            continue
        ids, batch = zip(*valid)
        idx = torch.tensor(ids, device=h.device)
        y = stack(batch, "observed")
        args = h[idx], anchor[idx], stack(batch, "action"), goal[idx], y, 1+2*t
        advanced, issued = (checkpoint(transition, *args, use_reentrant=False)
                            if use_ckpt else transition(*args))
        actual_error = actual_error + (issued-y).square().mean(-1).sum()
        h = h.index_copy(0, idx, advanced)
        anchor = anchor.index_copy(0, idx, y)
        check.append(torch.isfinite(advanced.detach()).all())

    fact_count, probe_count = _target_counts(episodes)
    weights = log_ratio.exp()
    advantages = weights.new_tensor(leave_one_out(episodes))
    activity = (advantages * log_ratio.expm1()).mean()
    grounding = (actual_error + probe_error) / (fact_count + probe_count)
    if not (torch.stack(check).all() and torch.isfinite(weights).all()
            and (weights > 0).all() and torch.isfinite(activity+grounding)):
        raise FloatingPointError("Invalid complete trajectory, probability ratio or physical loss")
    info = dict(weights=weights.detach().tolist(), advantages=advantages.tolist(),
                activity=float(activity.detach()), grounding=float(grounding.detach()),
                actual_count=fact_count, probe_count=probe_count,
                actual_sse=float(actual_error.detach()), probe_sse=float(probe_error.detach()),
                decisions=sum(map(len, choices.values())))
    return activity, grounding, initial, info


def _like(tensor, reference):
    return tensor.detach().to(device=reference.device, dtype=reference.dtype)


def _chosen_log_probability(model, state, goal, decision, *, check_behavior):
    actions = _like(decision["candidates"], state.hidden)
    scores = candidate_scores(model, state, actions, goal, checkpoint_forecast=torch.is_grad_enabled())
    temperature = min(2, actions.shape[1]) * goal.shape[-1]
    probability = mixed_probabilities(scores, int(decision["native_index"]), temperature)
    if check_behavior:
        # Replays and live sampling use the same scoring and mixture. Checking
        # the whole distribution catches state misalignment and stale weights.
        torch.testing.assert_close(scores.detach(), _like(decision["scores"], scores),
                                   rtol=2e-5, atol=2e-5, msg="Recorded behavior scores do not match replay")
        torch.testing.assert_close(probability.detach(), _like(decision["probabilities"], probability),
                                   rtol=2e-5, atol=2e-7, msg="Recorded mixture does not match replay")
    return probability[int(decision["selected_index"])].log()


def _ground_probes(model, state, goal, decision):
    indices = decision["probe_indices"].to(device=state.hidden.device)
    actions = _like(decision["candidates"], state.hidden).index_select(0, indices)
    predicted = model.rollout(state, actions[None], goal, checkpoint_forecast=torch.is_grad_enabled())[0]
    target = _like(decision["probe_observations"], predicted)
    return (predicted - target).square().mean(-1).sum()


@torch.no_grad()
def _saved_states(model, episode, reference, timing, verify_behavior):
    goal = _like(episode["goal"], reference)[None]
    anchor = _like(episode["initial_anchor"], reference)[None]
    state = model.initial(anchor)
    hidden = [state.hidden.detach().cpu().clone()]
    anchors = [episode["initial_anchor"]]
    for block in episode["blocks"]:
        if block["observed"] is None:
            break
        action = _like(block["action"], reference)[None]
        observed = _like(block["observed"], reference)[None]
        pending = model.prior(state, action, preparation_goal(state, goal, timing))
        state = model.receive(pending, observed)
        if not torch.equal(state.anchor, observed) or not bool(state.hidden.isfinite().all()):
            raise ValueError("Factual replay must commit the measured anchor and a finite hidden state")
        if verify_behavior and "issued_prediction" in block:
            torch.testing.assert_close(pending.prediction[0], _like(block["issued_prediction"], pending.prediction),
                                       rtol=2e-5, atol=2e-5, msg="Recorded issued prediction does not match replay")
        if verify_behavior and "hidden_after" in block:
            torch.testing.assert_close(state.hidden[0], _like(block["hidden_after"], state.hidden),
                                       rtol=2e-5, atol=2e-5, msg="Recorded receipt hidden does not match replay")
        hidden.append(state.hidden.detach().cpu())
        anchors.append(block["observed"])
    return hidden, anchors


def _vjp(loss, hidden, parameters, accumulator, *, retain_graph=False):
    if not loss.requires_grad:
        return torch.zeros_like(hidden)
    # Hidden is the local leaf. The receipt forms keep both dG/dtheta and dG/dh.
    *parameter_grads, hidden_grad = torch.autograd.grad(
        loss, (*parameters, hidden), allow_unused=True, retain_graph=retain_graph)
    for total, contribution in zip(accumulator, parameter_grads, strict=True):
        if contribution is not None:
            total.add_(contribution.detach())
    result = torch.zeros_like(hidden) if hidden_grad is None else hidden_grad.detach()
    if not bool(result.isfinite().all()):
        raise FloatingPointError("Nonfinite full-activity hidden adjoint")
    return result


def _contracted_receipt_forms(model, pending, observed, *adjoints):
    """Give differentiable scalar forms for fixed cotangents of the exact factual update."""
    p, prediction = pending.hidden, pending.prediction
    with torch.no_grad():
        jacobian = model.observation_jacobian(pending)
        transpose = jacobian.mT
        identity = torch.eye(prediction.shape[-1], device=prediction.device, dtype=prediction.dtype)
        system = jacobian @ transpose + identity
        innovation = observed - prediction
        w = torch.linalg.solve(system, innovation[..., None]).squeeze(-1)
        displacement = (transpose @ w[..., None]).squeeze(-1)

    # Form only the two needed Jacobian contractions with higher-order graphs.
    # Their dependence on p and the readout parameters must remain differentiable.
    weighted_jacobian, = torch.autograd.grad(prediction, p, w, create_graph=True)
    forms = []
    for adjoint in adjoints:
        if adjoint is None:
            forms.append(None)
            continue
        with torch.no_grad():
            cotangent = adjoint.flatten(1).detach()
            v = torch.linalg.solve(system, jacobian @ cotangent[..., None]).squeeze(-1)
            k = cotangent - (transpose @ v[..., None]).squeeze(-1)
        dual_jacobian, = torch.autograd.grad(prediction, p, v, create_graph=True)
        forms.append((cotangent * p.flatten(1)).sum() - (v * prediction).sum()
                     + (k * weighted_jacobian.flatten(1)).sum()
                     - (displacement * dual_jacobian.flatten(1)).sum())
    return forms


def _receipt_vjps(model, state, goal, block, timing, parameters, totals, act_future, phys_future, divisor,
                  *, contracted=False):
    if divisor is None and act_future is None:
        return None, None
    action = _like(block["action"], state.hidden)[None]
    observed = _like(block["observed"], state.hidden)[None]
    pending = model.prior(state, action, preparation_goal(state, goal, timing))
    act_form = phys_form = None
    if act_future is not None or phys_future is not None:
        if contracted and model.mechanism == "incremental":
            act_form, phys_form = _contracted_receipt_forms(model, pending, observed, act_future, phys_future)
        else:
            downstream = model.receive(pending, observed).hidden
            if act_future is not None:
                act_form = (downstream * act_future).sum()
            if phys_future is not None:
                phys_form = (downstream * phys_future).sum()
    if divisor is None:
        return _vjp(act_form, state.hidden, parameters, totals.activity), None
    squared_error = (pending.prediction - observed).square().mean()
    physical = squared_error / divisor
    if phys_form is not None:
        physical = physical + phys_form
    act = None
    if act_form is not None:
        act = _vjp(act_form, state.hidden, parameters, totals.activity, retain_graph=True)
    phys = _vjp(physical, state.hidden, parameters, totals.grounding)
    totals.factual_squared_error += float(squared_error.detach())
    return act, phys


def _decision_vjps(model, state, goal, decision, coefficient, verify_behavior, parameters, totals, divisor):
    act = phys = None
    if coefficient:
        local = coefficient * _chosen_log_probability(model, state, goal, decision, check_behavior=verify_behavior)
        totals.activity_loss += float(local.detach())
        act = _vjp(local, state.hidden, parameters, totals.activity)
    elif verify_behavior:
        with torch.no_grad():
            _chosen_log_probability(model, state, goal, decision, check_behavior=True)
    if divisor is not None and len(decision["probe_indices"]):
        probe_error = _ground_probes(model, state, goal, decision)
        totals.candidate_squared_error += float(probe_error.detach())
        phys = _vjp(probe_error / divisor, state.hidden, parameters, totals.grounding)
    return act, phys


def _add_adjoint(first, second):
    if first is None:
        return second
    if second is None:
        return first
    continued = first + second
    if not bool(continued.isfinite().all()):
        raise FloatingPointError("Nonfinite sum of continuation and local hidden adjoints")
    return continued


def _initial_credit(model, anchor, parameters, totals, activity, grounding):
    # The first hidden state contains the trainable native role slots. It is
    # separate from any of the reconstructed local leaves above.
    initial = model.initial(anchor).hidden
    if activity is not None:
        _vjp((initial * activity).sum(), initial, parameters, totals.activity,
             retain_graph=grounding is not None)
    if grounding is not None:
        _vjp((initial * grounding).sum(), initial, parameters, totals.grounding)


def _reverse_episode(model, episode, timing, coefficient, verify_behavior, parameters, totals, divisor,
                     *, contracted=False):
    reference = parameters[0]
    goal = _like(episode["goal"], reference)[None]
    hidden, anchors = _saved_states(model, episode, reference, timing, verify_behavior)
    by_block = {int(decision["block_index"]): decision for decision in episode["decisions"]}
    activity = physical = None
    # Every block is visited, including the earliest history. The last saved
    # root may be a terminal partial block's pre-issuance state.
    for t in range(len(hidden) - 1, -1, -1):
        root = HiddenState(_like(hidden[t], reference).requires_grad_(), _like(anchors[t], reference)[None])
        if t + 1 < len(hidden):
            activity, physical = _receipt_vjps(model, root, goal, episode["blocks"][t], timing,
                                                parameters, totals, activity, physical, divisor, contracted=contracted)
        if t in by_block:
            a_local, p_local = _decision_vjps(model, root, goal, by_block[t], coefficient,
                                               verify_behavior, parameters, totals, divisor)
            activity = _add_adjoint(activity, a_local)
            physical = _add_adjoint(physical, p_local)
    _initial_credit(model, _like(anchors[0], reference)[None], parameters, totals, activity, physical)


def _norm(gradients):
    return math.sqrt(sum(float(g.detach().double().square().sum()) for g in gradients))


@torch.enable_grad()
def activity_component_gradients(model, episodes, *, timing="early", progress_hook=None):
    """Reconstruct activity only, omitting exact zero terms and preserving source-grouped batch order."""
    named = _trainable(model)
    parameters = tuple(named.values())
    for episode in episodes:
        _check_episode(episode)
        if (episode.get("selection", "sample") != "sample" or episode.get("timing", timing) != timing):
            raise ValueError("Activity gradient requires direct samples from the replayed behavior policy")
    advantages = leave_one_out(episodes)
    active = [(episode, advantage) for episode, advantage in zip(episodes, advantages, strict=True) if advantage]
    totals = _empty_credit(parameters)
    source_totals = {}
    current_source = None
    for complete, (episode, advantage) in enumerate(active, 1):
        source = episode["source"]
        if source != current_source:
            if source in source_totals:
                raise ValueError("Activity reconstruction expects the original source-grouped batch order")
            source_totals[source] = ([gradient.clone() for gradient in totals.activity], totals.activity_loss)
            current_source = source
        _reverse_episode(model, episode, timing, advantage / len(episodes), True, parameters, totals, None)
        if progress_hook is not None:
            progress_hook(complete, len(active), episode)
    source_vectors = {}
    source_losses = {}
    next_grad, next_loss = totals.activity, totals.activity_loss
    for source, (before, before_loss) in reversed(list(source_totals.items())):
        source_vectors[source] = {name: (later - earlier).cpu() for name, later, earlier in
                                  zip(named, next_grad, before, strict=True)}
        source_losses[source] = next_loss - before_loss
        next_grad, next_loss = before, before_loss
    if any(not bool(g.isfinite().all()) for g in totals.activity):
        raise FloatingPointError("Nonfinite reconstructed activity gradient")
    return dict(gradients={name: grad.cpu() for name, grad in zip(named, totals.activity, strict=True)},
                activity_loss=totals.activity_loss, signed_advantages=advantages,
                source_gradients=source_vectors, source_losses=source_losses, active_episodes=len(active))


@torch.enable_grad()
def activity_batch_gradients(model, episodes, *, timing="early", activity_weight=1.0, grounding_weight=0.1,
                             progress_hook=None, contracted_receipts=True):
    """Populate exact batch .grad; perform no parameter updates or new environment calls.

    Grounding is the mean over factual and probed blocks of their latent MSE.
    The physical-only matched arm can be off-policy and does not recompute
    or verify the actor's log probabilities.
    Contracted receipts use the same forward state and an exact local VJP.
    """
    if (not episodes or not math.isfinite(activity_weight) or activity_weight < 0
            or not math.isfinite(grounding_weight) or grounding_weight <= 0):
        raise ValueError("Expected recorded episodes and finite activity/grounding weights")
    named = _trainable(model)
    parameters = tuple(named.values())
    for episode in episodes:
        _check_episode(episode)
        if activity_weight and (episode.get("selection", "sample") != "sample"
                                or episode.get("timing", timing) != timing):
            raise ValueError("Activity gradient requires direct samples from the replayed behavior policy")
    factual_count, candidate_count = _target_counts(episodes)
    divisor = factual_count + candidate_count
    if divisor <= 0:
        raise ValueError("The activity batch contains no actual physical supervision")
    advantages = leave_one_out(episodes)
    totals = _empty_credit(parameters)
    use_contraction = contracted_receipts and model.mechanism == "incremental"
    for completed, (episode, advantage) in enumerate(zip(episodes, advantages, strict=True), 1):
        _reverse_episode(model, episode, timing, advantage / len(episodes) if activity_weight else 0.0,
                         bool(activity_weight), parameters, totals, divisor, contracted=use_contraction)
        if progress_hook is not None and (completed % 4 == 0 or completed == len(episodes)):
            progress_hook(completed, len(episodes))
    combined = [activity_weight * a + grounding_weight * p
                for a, p in zip(totals.activity, totals.grounding, strict=True)]
    if any(not bool(g.isfinite().all()) for group in (totals.activity, totals.grounding, combined) for g in group):
        raise FloatingPointError("Nonfinite full-activity parameter gradient")
    for parameter, gradient in zip(parameters, combined, strict=True):
        parameter.grad = gradient
    grounding_loss = (totals.factual_squared_error + totals.candidate_squared_error) / divisor
    activity_norm = _norm(totals.activity)
    return dict(activity_loss=totals.activity_loss, grounding_loss=grounding_loss,
                total_loss=activity_weight * totals.activity_loss + grounding_weight * grounding_loss,
                receipt_vjp="contracted" if use_contraction else "original",
                activity_grad_norm=activity_norm, grounding_grad_norm=_norm(totals.grounding),
                combined_grad_norm=_norm(combined), activity_credit_nonzero=bool(activity_norm),
                signed_advantages=advantages, episodes=len(episodes), decisions=sum(len(e["decisions"]) for e in episodes),
                factual_receipts=factual_count, candidate_target_blocks=candidate_count,
                factual_mse=totals.factual_squared_error / factual_count if factual_count else None,
                candidate_mse=totals.candidate_squared_error / candidate_count if candidate_count else None,
                parameter_activity_grad_norm={name: _norm([g]) for name, g in zip(named, totals.activity, strict=True)},
                parameter_grounding_grad_norm={name: _norm([g]) for name, g in zip(named, totals.grounding, strict=True)},
                parameter_combined_grad_norm={name: _norm([g]) for name, g in zip(named, combined, strict=True)},
                source_failures=dict(Counter(e["source"] for e in episodes if not e["success"])))


def _full_autograd_loss(model, episode, timing, coefficient, grounding_weight, reference):
    goal = _like(episode["goal"], reference)[None]
    state = model.initial(_like(episode["initial_anchor"], reference)[None])
    by_block = {int(decision["block_index"]): decision for decision in episode["decisions"]}
    activity = reference.new_zeros(())
    grounding = reference.new_zeros(())
    factual_count, candidate_count = _target_counts([episode])
    for t, block in enumerate(episode["blocks"]):
        if t in by_block:
            decision = by_block[t]
            activity = activity + coefficient * _chosen_log_probability(model, state, goal, decision, check_behavior=True)
            if len(decision["probe_indices"]):
                grounding = grounding + _ground_probes(model, state, goal, decision)
        if block["observed"] is not None:
            pending = model.prior(state, _like(block["action"], reference)[None], preparation_goal(state, goal, timing))
            observed = _like(block["observed"], reference)[None]
            grounding = grounding + (pending.prediction - observed).square().mean()
            state = model.receive(pending, observed)
    return activity + grounding_weight * grounding / (factual_count + candidate_count)


@torch.enable_grad()
def check_adjoint_consistency(model, episode, *, timing="early", grounding_weight=0.1, max_blocks=3):
    """Compare a bounded actual prefix with an untruncated automatic-differentiation graph.

    A fixed nonzero diagnostic coefficient exercises activity credit even if
    this trace's future batch has a zero leave-one-out advantage. No .grad is
    populated and no model or optimizer state is changed.
    """
    prefix = dict(episode, blocks=episode["blocks"][:max_blocks], decisions=[
        d for d in episode["decisions"] if int(d["block_index"]) < max_blocks])
    if len(prefix["decisions"]) < 2:
        raise ValueError("Adjoint consistency needs a real prefix with two recorded decisions")
    _check_episode(prefix)
    named = _trainable(model)
    parameters = tuple(named.values())
    totals = _empty_credit(parameters)
    _reverse_episode(model, prefix, timing, 1.0, True, parameters, totals, sum(_target_counts([prefix])))
    full = _full_autograd_loss(model, prefix, timing, 1.0, grounding_weight, parameters[0])
    gradients = torch.autograd.grad(full, parameters, allow_unused=True)
    differences = {}
    for (name, parameter), act, phys, expected in zip(named.items(), totals.activity, totals.grounding, gradients, strict=True):
        reconstructed = act + grounding_weight * phys
        expected = torch.zeros_like(parameter) if expected is None else expected
        differences[name] = float((reconstructed - expected).abs().max())
        torch.testing.assert_close(reconstructed, expected, rtol=2e-4, atol=2e-6,
                                   msg=f"Adjoint and full autograd differ at {name}")
    return dict(blocks=len(prefix["blocks"]), decisions=len(prefix["decisions"]),
                max_abs_parameter_error=max(differences.values()), parameter_max_abs_error=differences,
                activity_grad_norm=_norm(totals.activity), passed=True)
