"""One registered training-side mini experiment using actual Ant activity outcomes."""
from pathlib import Path
import json
import sys
import time

import h5py
import numpy as np
import psutil
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from activity_targets import ant_activity_outcome
from tension import ActivityPreparation, ActivityReceiver, ActivityState
from ant_host import AntHost, AntVisualSource

ROOTS = (4, 23, 46)
HORIZON = 23
BUDGET = 350
MATCHED_HISTORY_ARMS = ('matched_early', 'matched_late')
MATCHED_GOAL_ARMS = ('goal_at_receipt', 'goal_at_query')
MATCHED_ARMS = MATCHED_HISTORY_ARMS + MATCHED_GOAL_ARMS


def matched_receipt_rule(arm, j, receipt_index):
    """Rule used on real receipt j by a whole-prefix or single-receipt comparison."""
    if arm not in MATCHED_ARMS:
        raise ValueError("Expected a matched history or goal arm")
    if receipt_index is None or j == receipt_index:
        return arm
    early, late = MATCHED_HISTORY_ARMS if arm in MATCHED_HISTORY_ARMS else MATCHED_GOAL_ARMS
    return late if j < receipt_index else early


def append(path, row):
    with path.open("a", encoding="utf-8") as out:
        print(json.dumps(row, allow_nan=False), file=out)


class FactualPilot(nn.Module):
    def __init__(self, host, *, first_arrival=False, matched_readout=False, matched_query_state='previous'):
        super().__init__()
        if matched_query_state not in ('previous', 'committed'):
            raise ValueError('Choose previous or committed matched_query_state')
        if matched_query_state != 'previous' and not matched_readout:
            raise ValueError('committed matched_query_state requires matched_readout')
        self.host = host
        self.matched_query_state = matched_query_state
        self.receiver = ActivityReceiver(host_width=384, history_length=1,
                                         goal_width=256 if first_arrival else 384)
        if first_arrival:
            from first_arrival import FirstArrivalHead
            self.first_arrival_head = FirstArrivalHead()
        else:
            self.scorer = nn.Sequential(nn.Linear(192 + 384 + 1, 192), nn.GELU(),
                                        nn.Linear(192, 1), nn.Sigmoid())
        self.history_readout = None
        if matched_readout:
            self.history_readout = nn.Linear(self.receiver.width, self.receiver.host_width, bias=False)
            nn.init.zeros_(self.history_readout.weight)

    def prepare_matched(self, state, last_raw_window, packed_block, goal, remaining, arm):
        """Prepare a native read before the image; goal arms omit goal from Advance.

        Both goal arms retain old S in gain. Only goal_at_receipt supplies the
        explicit goal there, so goal_at_query has no goal input along its prefix.
        """
        if self.history_readout is None or arm not in MATCHED_ARMS:
            raise ValueError('Enable matched_readout and select a matched arm')
        if packed_block.shape != (len(goal), 1, 40):
            raise ValueError('Expected exactly one previously executed five-control block')
        return self.receiver.prepare(state, last_raw_window, self.host.action_embedding(packed_block)[:, 0],
                                     goal, remaining, condition_gain_on_state=arm != 'matched_late',
                                     condition_gain_on_goal=arm != 'goal_at_query',
                                     condition_advance_on_goal=arm not in MATCHED_GOAL_ARMS)

    def matched_query_root(self, received, prestate, committed_state=None):
        """Read the selected real state in both arms without a query-time commit."""
        if self.history_readout is None:
            raise ValueError('Enable matched_readout before requesting a history-aware root')
        if received.shape != (len(prestate.value), self.receiver.host_width):
            raise ValueError('Expected one native received embedding per history')
        state = prestate
        if self.matched_query_state == 'committed':
            if committed_state is None:
                raise ValueError('committed matched_query_state requires committed_state')
            if not isinstance(committed_state, ActivityState) or committed_state.value.shape != prestate.value.shape:
                raise ValueError('Expected the actual committed ActivityState for this history')
            state = committed_state
        return received + self.history_readout(state.value)

    def _prepare_receipt(self, state, episode, j, goals, arm):
        src, packed = episode["src"], episode["packed"]
        last = src[j - 1].base[:, None]
        block = packed[:, j-1:j]
        remaining = goals.new_full((len(goals), 1), (BUDGET - j * 5) / BUDGET)
        if arm is None:
            return self.receiver.prepare(state, last, self.host.action_embedding(block)[:, 0], goals, remaining)
        return self.prepare_matched(state, last, block, goals, remaining, arm)

    def commit(self, state, episode, j, goals, *, arm=None):
        prep = self._prepare_receipt(state, episode, j, goals, arm)
        z, _ = self.host.read_visual(episode["src"][j], prep.gain)
        return self.receiver.advance(state, prep, z), z, prep.gain

    def paired_receipt_roots(self, episode, first, root, goals, *, arm='full', return_diagnostics=False):
        """Replay an identical factual prefix, changing only the next visual gain.

        The alternative gain comes from receiving the first real image with
        zero gain. Both paths still commit the prepared first image in their
        direct history. Later real arrivals continue on each path normally.
        Optional diagnostics expose the second gains and received tokens.
        Matched arms also expose the state pair used by their query readout.
        """
        if arm != 'full' and arm not in MATCHED_ARMS:
            raise ValueError('Select full or a matched factual reception path')
        if not 1 <= first < root <= BUDGET // 5 or root >= len(episode['src']) or root > episode['packed'].shape[1]:
            raise ValueError('Need two consecutive factual receipts through the query root')
        matched = arm in MATCHED_ARMS
        receipt_arm = arm if matched else None
        state = self.receiver.initial(len(goals), goals.device)
        for j in range(1, first):
            state, _, _ = self.commit(state, episode, j, goals, arm=receipt_arm)

        prep = self._prepare_receipt(state, episode, first, goals, receipt_arm)
        source = episode['src'][first]
        received, _ = self.host.read_visual(source, prep.gain)
        factual = self.receiver.advance(state, prep, received)
        # Match the suffix, input layout and batch size in the two readings.
        # The cached ordinary stem may have been encoded in a singleton batch.
        zero_read = ActivityPreparation(torch.zeros_like(prep.gain), prep.context)
        ordinary, _ = self.host.read_visual(source, zero_read.gain)
        blind = self.receiver.advance(state, zero_read, ordinary)

        second = first + 1
        actual_read = self._prepare_receipt(factual, episode, second, goals, receipt_arm)
        other_read = self._prepare_receipt(blind, episode, second, goals, receipt_arm)
        roots = {}
        diagnostics = dict(first=first, second=second, second_gain={}, second_received={}) if return_diagnostics else None
        if return_diagnostics and matched:
            diagnostics['query_history'] = {}
        for name, gain in (('factual', actual_read.gain), ('replaced_gain', other_read.gain)):
            prestate = factual
            z, _ = self.host.read_visual(episode['src'][second], gain)
            if return_diagnostics:
                diagnostics['second_gain'][name] = gain
                diagnostics['second_received'][name] = z
            # Advance gets real context in both paths. Only consequences
            # of the replacement may reach a later factual receipt.
            state = self.receiver.advance(prestate, ActivityPreparation(gain, actual_read.context), z)
            for j in range(second + 1, root + 1):
                prestate = state
                state, z, _ = self.commit(prestate, episode, j, goals, arm=receipt_arm)
            if matched:
                if return_diagnostics:
                    diagnostics['query_history'][name] = (prestate, state)
                query_state = {'committed_state': state} if self.matched_query_state == 'committed' else {}
                roots[name] = self.matched_query_root(z, prestate, **query_state)
            else:
                roots[name] = z
        return (roots, diagnostics) if return_diagnostics else roots

    def replay(self, episode, root, goals):
        state = self.receiver.initial(len(goals), goals.device)
        first_state = None
        for j in range(1, root + 1):
            state, z, gain = self.commit(state, episode, j, goals)
            if j == 1:
                first_state = state.value
        return state, z, gain, first_state

    def forecast(self, episode, root, z, score_goals, reference=False):
        preds = []
        for j in range(root, root + HORIZON):
            z, hidden = self.host.predict_hidden(z[:, None], episode["packed"][:, j:j+1],
                                                 reference=reference)
            preds.append(z)
        remaining = z.new_full((len(z), 1), (BUDGET - 5 * root) / BUDGET)
        prob = self.scorer(torch.cat((hidden, score_goals, remaining), -1)).squeeze(-1)
        return torch.stack(preds, dim=1), prob

    def iter_matched_factual_roots(self, episode, roots, goals, *, comparison='history', receipt_index=None,
                                   single_arm=None):
        """Continue two actual histories once, yielding private roots without commits.

        Requested roots must increase strictly. No outcome or post-root command
        is consumed, and yielding a query leaves both factual states untouched.
        With a one-based receipt_index, both programs use the late rule before
        that receipt, differ there, then apply the early rule to their own states.
        The returned arm names identify the rule used at the designated receipt.
        single_arm builds only that program's full factual graph when fitting it.
        """
        if comparison not in ('history', 'goal'):
            raise ValueError('Choose the history or goal reception comparison')
        if self.history_readout is None:
            raise ValueError('Matched roots require matched_readout')
        roots = tuple(roots)
        if (not roots or any(type(root) is not int or not 0 <= root <= BUDGET // 5 for root in roots)
                or any(left >= right for left, right in zip(roots, roots[1:]))):
            raise ValueError('Expected nonempty, strictly increasing integer roots within the activity')
        if receipt_index is not None and (type(receipt_index) is not int or not 1 <= receipt_index <= roots[-1]):
            raise ValueError('receipt_index must name a real receipt from 1 through the last requested root')
        if (roots[-1] >= len(episode['src']) or episode['packed'].ndim != 3
                or episode['packed'].shape[1] < roots[-1] or episode['packed'].shape[2] != 40):
            raise ValueError('Expected a factual prefix and its already executed control blocks')
        if (goals.ndim != 2 or goals.shape[1] != self.receiver.goal_width
                or episode['src'][0].base.shape != (len(goals), self.receiver.host_width)
                or episode['packed'].shape[0] != len(goals)):
            raise ValueError('Expected one native starting observation per declared goal')
        comparison_arms = MATCHED_HISTORY_ARMS if comparison == 'history' else MATCHED_GOAL_ARMS
        if single_arm is not None and single_arm not in comparison_arms:
            raise ValueError('single_arm must belong to the selected matched comparison')
        arms = comparison_arms if single_arm is None else (single_arm,)
        split = 1 if receipt_index is None else receipt_index
        shared = self.receiver.initial(len(goals), goals.device)
        requested = set(roots)
        if roots[0] == 0:
            yield 0, {arm: episode['src'][0].base for arm in arms}
        for j in range(1, split):
            prestate = shared
            shared, z, _ = self.commit(shared, episode, j, goals, arm=comparison_arms[1])
            if j in requested:
                query_state = {'committed_state': shared} if self.matched_query_state == 'committed' else {}
                query_root = self.matched_query_root(z, prestate, **query_state)
                yield j, {arm: query_root for arm in arms}
        states = {arm: shared for arm in arms}
        for j in range(split, roots[-1] + 1):
            query_roots = {}
            for arm in arms:
                prestate = states[arm]
                rule = matched_receipt_rule(arm, j, receipt_index)
                states[arm], z, _ = self.commit(prestate, episode, j, goals, arm=rule)
                if j in requested:
                    query_state = {'committed_state': states[arm]} if self.matched_query_state == 'committed' else {}
                    query_roots[arm] = self.matched_query_root(z, prestate, **query_state)
            if j in requested:
                yield j, query_roots

    def matched_factual_roots(self, episode, root, goals, *, comparison='history', receipt_index=None):
        """Single-root view of the shared chronological factual iterator."""
        return next(self.iter_matched_factual_roots(
            episode, (root,), goals, comparison=comparison, receipt_index=receipt_index))[1]

    def matched_activity_risk(self, episode, root, goals, *, comparison='history', receipt_index=None):
        """Brier risks on one factual continuation using the deployment activity_probability head.

        Replay only observed prefix frames. At query, consume the recorded controls,
        then use the observed activity outcome solely as the supervision target.
        Both comparisons retain the actual scoring goal and query-time history.
        """
        if self.history_readout is None or not hasattr(self, 'scorer'):
            raise ValueError('Matched activity risk requires matched_readout and the activity_probability head')
        if (root < 0 or root >= len(episode['src']) or root + HORIZON > BUDGET // 5
                or root + HORIZON > episode['packed'].shape[1] or episode['y'].shape != (len(goals),)):
            raise ValueError('Expected a factual prefix, 23 subsequent control blocks and one outcome per goal')
        risks = {}
        by_arm = self.matched_factual_roots(episode, root, goals, comparison=comparison, receipt_index=receipt_index)
        for arm, z in by_arm.items():
            _, probability = self.forecast(episode, root, z, goals)
            risks[arm] = (probability - episode['y']).square()
        return risks


@torch.no_grad()
def load_goals(data, host):
    groups = [data[f"goals/{j}"] for j in (8, 9)]
    rgb = np.stack([g["pixels"][0] for g in groups])
    proprio = np.stack([g["proprio"][0] for g in groups])
    goal_codes = host.prepare_visual(rgb, proprio).base
    return goal_codes, [g["sampled_xy"][0] for g in groups]


@torch.no_grad()
def load_episode(group, host, goal_xy):
    xy = group["raw_xy"][:]
    outcomes = [ant_activity_outcome(xy, g, budget_raw=BUDGET, query_raw=0) for g in goal_xy]
    batch = len(outcomes)
    if batch == 0:
        raise ValueError("Expected at least one declared goal")
    if not all(y.complete_budget_record for y in outcomes):
        return None
    if not np.array_equal(group["raw_indices"][:], np.arange(0, BUDGET + 1, 5)):
        raise ValueError("The native frames must cover the declared raw indices")
    # Encode each physical arrival once. All goal declarations share read-only
    # views of that arrival and the same executed controls.
    sources = []
    if len(group["pixels"]) != len(group["raw_indices"]) or len(group["proprio"]) != len(group["raw_indices"]):
        raise ValueError("Expected one RGB and proprio observation per sampled time")
    for rgb, proprio in zip(group["pixels"], group["proprio"]):
        source = host.prepare_visual(rgb[None], proprio[None])
        sources.append(AntVisualSource(
            source.tokens.expand(batch, -1, -1), source.cls.expand(batch, -1),
            source.base.expand(batch, -1), source.patches.expand(batch, -1, -1),
            source.proprio.expand(batch, -1)))
    controls = group["actions"][:].reshape(1, BUDGET, 8)
    packed = host.pack_actions(torch.from_numpy(controls)).expand(batch, -1, -1)
    y = sources[0].base.new_tensor([float(v.success) for v in outcomes])
    return dict(src=sources, packed=packed, y=y, first=[v.first_hit_raw_exact for v in outcomes])


def errors(result, episode, root):
    predictions, probability = result
    truth = torch.stack([s.base for s in episode["src"][root+1:root+1+HORIZON]], dim=1)
    return (predictions - truth).square().mean(dim=(1, 2)), (probability - episode["y"]).square()


def backward_pair(model, episode, root, goals, *, pair_weight=1.0):
    """Accumulate two declared goals' contribution at a single parameter snapshot."""
    _, z, gain, first_state = model.replay(episode, root, goals)
    gain.retain_grad()
    full = model.forecast(episode, root, z, goals)
    zero = model.forecast(episode, root, episode["src"][root].base, goals)
    mse_full, brier_full = errors(full, episode, root)
    mse_zero, brier_zero = errors(zero, episode, root)
    task_gain, task_first = torch.autograd.grad(brier_full.mean(), (gain, first_state), retain_graph=True)
    loss = ((brier_full + brier_zero + .1 * (mse_full + mse_zero)) / 2).mean()
    # autograd.grad can populate a retained non-leaf grad. Keep the task-only
    # probe out of the following combined-loss diagnostic.
    gain.grad = None
    (pair_weight * loss).backward()
    return dict(loss=float(loss.detach()),
               gain_gradient=float(gain.grad.norm()), gain_norm=float(gain.detach().norm()),
               brier_gain_gradient=float(task_gain.norm()), brier_first_state_gradient=float(task_first.norm()),
               brier_full=float(brier_full.mean().detach()), mse_full=float(mse_full.mean().detach()))


def learn(model, episode, root, goals, optimizer):
    optimizer.zero_grad(set_to_none=True)
    row = backward_pair(model, episode, root, goals)
    trainable = [p for p in model.parameters() if p.requires_grad]
    row["global_gradient"] = float(nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True))
    optimizer.step()
    return row


@torch.no_grad()
def evaluate(model, episode, episode_id, goals, folder, *, goal_ids=(8, 9)):
    state = model.receiver.initial(2, goals.device)
    for j in range(1, max(ROOTS) + 1):
        state, z, gain = model.commit(state, episode, j, goals)
        if j not in ROOTS:
            continue
        full = model.forecast(episode, j, z, goals)
        delayed, late_z, _, _ = model.replay(episode, j, goals)
        late = model.forecast(episode, j, late_z, goals)
        delta = max(float((a-b).abs().max()) for a,b in
                    ((delayed.value,state.value), (late_z,z), (late[0],full[0]), (late[1],full[1])))
        torch.testing.assert_close(late[0], full[0], atol=1e-5, rtol=1e-5)
        raw = episode["src"][j].base
        variants = dict(full=full, no_prep=model.forecast(episode, j, raw, goals),
                        swapped_goal=model.forecast(episode, j, z.flip(0), goals),
                        exact_late=late, F0=model.forecast(episode, j, raw, goals, reference=True))
        # Same two old preparations applied to two actual images. This is an internal
        # interaction intervention. The previous image is not a second physical future.
        previous, _ = model.host.read_visual(episode["src"][j-1], gain)
        interaction = (z[0] - z[1]) - (previous[0] - previous[1])
        prior_full = model.forecast(episode, j, previous, goals)[1]
        prior_swap = model.forecast(episode, j, previous.flip(0), goals)[1]
        score_interaction = (full[1] - variants["swapped_goal"][1]) - (prior_full - prior_swap)
        append(folder/"receptions.jsonl", dict(episode=episode_id, goal_episodes=list(goal_ids), raw=5*j,
               preparation_goal_delta=float((gain[0]-gain[1]).norm()),
               native_goal_delta=float((z[0]-z[1]).norm()),
               prediction_goal_delta=float((full[0][0]-full[0][1]).norm()),
               two_image_interaction=float(interaction.norm()),
               two_image_score_interaction=score_interaction.tolist(), exact_late_max_abs=delta,
               full_request_receptions=0, late_request_receptions=j,
               total_receptions_per_single_query=j, predictors_per_query=HORIZON))
        for name, result in variants.items():
            mse, risk = errors(result, episode, j)
            for k in range(2):
                append(folder/"development.jsonl", dict(episode=episode_id, goal_episode=goal_ids[k],
                       raw=5*j, arm=name, success=bool(episode["y"][k]), first_hit=episode["first"][k],
                       probability=None if name=="F0" else float(result[1][k]),
                       brier=None if name=="F0" else float(risk[k]), mse=float(mse[k])))


def main():
    source_report = json.loads((HERE/"data_report.json").read_text())
    if source_report["status"] != "fixed_ant_training_material_ready":
        raise ValueError("Source acquisition incomplete")
    verified = json.loads((HERE/"verification.json").read_text())
    if verified["status"] != "verified_fixed_ant_training_material":
        raise ValueError("Source continuity has not been verified")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(min(1., 4 * 1024**3 / torch.cuda.get_device_properties(0).total_memory))
    host = AntHost(device=str(device))
    host.enable_entry_adapter()
    model = FactualPilot(host).to(device).eval()
    trainable = {k:p for k,p in model.named_parameters() if p.requires_grad}
    if not trainable or not any("entry_adapter" in key for key in trainable):
        raise ValueError("Missing small native predictor adaptation")
    if any(not k.startswith(("receiver.", "scorer.", "host.entry_adapter.")) for k in trainable):
        raise ValueError("Unexpected trainable host parameters")
    optimizer = torch.optim.Adam(trainable.values(), lr=.0001)
    folder = HERE/"learning"
    folder.mkdir(exist_ok=False)
    started = time.perf_counter()
    updates = 0
    with h5py.File(HERE/"ant_activity_data.h5", "r") as data, sdpa_kernel(SDPBackend.MATH):
        goals, xy = load_goals(data, host)
        for i in range(8):
            ep = load_episode(data[f"episodes/{i}"], host, xy)
            if ep is None:
                append(folder/"episodes.jsonl", dict(episode=i, eligible=False))
                continue
            append(folder/"episodes.jsonl", dict(episode=i, eligible=True, first_hit=ep["first"]))
            if i < 6:
                for j in ROOTS:
                    row = learn(model, ep, j, goals, optimizer)
                    updates += 1
                    append(folder/"training.jsonl", dict(step=updates, episode=i, raw=j*5, **row))
            else:
                evaluate(model, ep, i, goals, folder)
            print(f"Episode {i} finished, {updates} optimizer updates", flush=True)
            del ep
    torch.save({k:p.detach().cpu() for k,p in trainable.items()}, folder/"trained.pt")
    rows = [json.loads(line) for line in (folder/"development.jsonl").read_text().splitlines()] if (folder/"development.jsonl").exists() else []
    summary = dict(updates=updates, trainable_parameters=sum(p.numel() for p in trainable.values()),
                   optimizer_seed=0, elapsed_seconds=time.perf_counter()-started,
                   process_peak_wset=psutil.Process().memory_info().peak_wset,
                   peak_cuda_reserved=torch.cuda.max_memory_reserved(), development={})
    for arm in sorted({r["arm"] for r in rows}):
        sub = [r for r in rows if r["arm"] == arm]
        summary["development"][arm] = {k:float(np.mean([r[k] for r in sub if r[k] is not None]))
                                       for k in ("mse", "brier") if any(r[k] is not None for r in sub)}
    (folder/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
