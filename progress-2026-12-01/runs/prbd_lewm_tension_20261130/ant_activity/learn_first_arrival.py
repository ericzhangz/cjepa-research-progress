"""Learn a pre-query visual reception against the task distribution consumed at planning."""
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import h5py
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ant_host import AntHost
from contrast_late import minimum_norm_fit, native_innovation_training_loss
from first_arrival import category_from_first_hit
from learn_factual import FactualPilot, MATCHED_ARMS, MATCHED_HISTORY_ARMS, append

HERE = Path(__file__).resolve().parent
DATA = HERE / "original_goal_data" / "goal_activity_learning.h5"
OUT = DATA.parent / "first_arrival_learning"
CALIBRATE = tuple(range(1559, 1565))
LEARN = tuple(range(1565, 1571))
DEV = tuple(range(1571, 1575))
ROOTS = (*range(0, 66, 5), 69)  # native blocks; raw0,25,...,325,345


def make_pilot(device, *, matched_readout=False, matched_query_state='previous', load_receiver=True,
               load_adapter=True):
    if not isinstance(load_receiver, bool):
        raise TypeError('load_receiver must be bool')
    if not isinstance(load_adapter, bool):
        raise TypeError('load_adapter must be bool')
    host = AntHost(device)
    host.enable_entry_adapter()
    pilot = FactualPilot(host, first_arrival=True, matched_readout=matched_readout,
                         matched_query_state=matched_query_state).to(device).eval()
    if load_adapter:
        old = torch.load(HERE / "extension_learning/trained.pt", weights_only=True, map_location=device)
        adapter = {k.removeprefix("host.entry_adapter."): v for k, v in old.items()
                   if k.startswith("host.entry_adapter.")}
        host.entry_adapter.load_state_dict(adapter)
    if load_receiver:
        old_receiver = torch.load(HERE / "assignment_learning/receiver.pt", weights_only=True, map_location=device)
        # Layout of the old context: S, raw history, validity, action, goal, remaining.
        start_goal = 192 + 384 + 1 + 384
        for key in ("prepare_map.0.weight", "advance_map.0.weight"):
            w = old_receiver[key]
            old_receiver[key] = torch.cat((w[:, :start_goal+256], w[:, start_goal+384:]), dim=1)
        pilot.receiver.load_state_dict(old_receiver)
    return pilot.requires_grad_(False)


def load_deployed(device):
    pilot = make_pilot(device)
    learned = torch.load(OUT / "trained.pt", weights_only=True, map_location=device)
    pilot.receiver.load_state_dict(learned["receiver"])
    pilot.first_arrival_head.load_state_dict(learned["head"])
    return pilot.eval().requires_grad_(False)


@torch.no_grad()
def public_episode(host, group, *, through_root=70):
    # No goal body and no simulator state in this function.
    if type(through_root) is not int or not 0 <= through_root <= 70:
        raise ValueError("Expected a public prefix ending at native root 0..70")
    if (group["pixels"].shape[1:] != (64, 64, 3) or group["proprio"].shape[1:] != (27,)
            or group["actions"].shape[1:] != (5, 8)
            or len(group["pixels"]) < through_root+1 or len(group["proprio"]) < through_root+1
            or len(group["actions"]) < through_root):
        raise ValueError("Incomplete native activity prefix")
    if through_root == 70 and (len(group["pixels"]), len(group["proprio"]), len(group["actions"])) != (71, 71, 70):
        raise ValueError("Incomplete native activity record")
    goals = host.encode_visual_goal(group["goal_rgb"][:][None])
    rgb, body = group["pixels"][:through_root+1], group["proprio"][:through_root+1]
    sources = [host.prepare_visual(x[None], y[None]) for x, y in zip(rgb, body)]
    if through_root:
        controls = group["actions"][:through_root]
        packed = host.pack_actions(controls.reshape(1, 5*through_root, 8))
    else:
        packed = goals.new_empty((1, 0, 40))
    distance = torch.stack([(s.base[:, :256] - goals).square().mean() for s in sources])
    return dict(src=sources, packed=packed, goal=goals, distance=distance)


def first_hit(group):
    success = group["raw_success"][:].reshape(-1)
    if success.shape != (351,) or not np.isin(success, (0, 1)).all():
        raise ValueError("Need dense official success through the deadline")
    hit = np.flatnonzero(success[1:])
    return int(hit[0] + 1) if len(hit) else None


def horizon(root):
    return min(23, 70-root)


def predictions(pilot, ep, roots, *, action_grad=False):
    """Batch roots sharing a horizon; each uses only its own subsequent executed commands."""
    batches = defaultdict(list)
    for j in roots:
        batches[horizon(j)].append(j)
    out = {}
    for h, indices in batches.items():
        actions = torch.cat([ep["packed"][:, j:j+h] for j in indices])
        if action_grad:
            actions = actions.detach().requires_grad_(True)
        z = torch.cat([roots[j] for j in indices])
        path = predicted_path(pilot, z, actions)
        for b,j in enumerate(indices):
            out[j] = (path[b:b+1], actions)
    return out


def predicted_path(pilot, z, actions):
    states = [z]
    for step in range(actions.shape[1]):
        z = pilot.host.predict(z[:, None], actions[:, step:step+1])
        states.append(z)
    return torch.stack(states, 1)[:, None]


def read(head, trajectory, ep, j):
    remaining = trajectory.new_tensor([(70-j)/70])
    return head(trajectory, ep["goal"], remaining)


def paired_plan_distributions(pilot, ep, first, root, plan, *, arm='full', through_blocks=None):
    """Commit the real prefix, then score one explicitly supplied normalized plan."""
    goals = ep["goal"]
    if goals.shape != (1, 256) or not hasattr(pilot, 'first_arrival_head'):
        raise ValueError('Expected one original RGB goal and the first_arrival consumer')
    if (plan.ndim != 3 or plan.shape[0] != 1 or plan.shape[2] != 40
            or not 1 <= plan.shape[1] <= horizon(root) or not bool(torch.isfinite(plan).all())):
        raise ValueError('Expected one finite packed plan inside the remaining planning horizon')
    if through_blocks is not None:
        if type(through_blocks) is not int or not 0 <= through_blocks <= plan.shape[1]:
            raise ValueError('Invalid observed horizon for this plan')
        plan = plan[:, :through_blocks]
    roots = pilot.paired_receipt_roots(ep, first, root, goals, arm=arm)
    return {name: read(pilot.first_arrival_head, predicted_path(pilot, z, plan), ep, root)
            for name, z in roots.items()}


def paired_receipt_failure(pilot, ep, first, root, *, arm='full'):
    """Score later executed controls. These may include later feedback decisions."""
    if not 1 <= root < 70 or ep["packed"].shape[1] < root + horizon(root):
        raise ValueError('Need executed controls from the query to its scoring horizon')
    plan = ep["packed"][:, root:root+horizon(root)]
    laws = paired_plan_distributions(pilot, ep, first, root, plan, arm=arm)
    return {name: dist.terminal_survival for name, dist in laws.items()}


@dataclass
class IssuedPlanEvidence:
    """Compatible first-arrival categories for one selected plan in one real activity."""
    root: int
    plan: np.ndarray
    followed_controls: int
    earliest_category: int
    latest_category: int
    activity_id: str | None = None
    raw_actions: np.ndarray | None = None
    raw_success: np.ndarray | None = None

    @classmethod
    def from_log(cls, solve, steps, *, activity_id=None):
        """steps are ordered from raw1 through this commitment, stopping before another plan acts."""
        if activity_id is not None and (not isinstance(activity_id, str) or not activity_id):
            raise ValueError('activity_id must identify the actual recording and declared goal')
        root_raw = solve['before_raw_step']
        plan = np.asarray(solve['selected_normalized_actions'])
        queue = np.asarray(solve['selected_raw_execution_actions'])
        if (type(root_raw) is not int or not 0 <= root_raw < 350 or root_raw % 5
                or solve['public_version'] != root_raw // 5):
            raise ValueError('Invalid planning clock or public version')
        root = root_raw // 5
        if (plan.ndim != 3 or plan.shape[0] != 1 or plan.shape[2] != 40
                or not 1 <= plan.shape[1] <= horizon(root) or not np.isfinite(plan).all()):
            raise ValueError('Invalid selected normalized plan')
        h = plan.shape[1]
        if (queue.ndim != 3 or queue.shape[0] != 1 or queue.shape[2] != 8
                or not 1 <= queue.shape[1] <= 5*h or not np.isfinite(queue).all()):
            raise ValueError('Invalid issued raw control queue')
        followed = len(steps) - root_raw
        if not 0 <= followed <= queue.shape[1]:
            raise ValueError('Supply the dense history only through the recorded commitment')
        first_hit_raw = None
        raw_actions = []
        raw_success = np.zeros(len(steps)+1, dtype=np.int64) if activity_id is not None else None
        for raw, step in enumerate(steps, 1):
            if step['raw_step'] != raw:
                raise ValueError('Nonconsecutive executed steps')
            observed = np.asarray(step['info_success'])
            if observed.shape != (1, 1) or observed.item() not in (0, 1):
                raise ValueError('Expected one dense official success flag per control')
            if raw > root_raw and not np.array_equal(
                    np.asarray(step['executed_action']), queue[:, raw-root_raw-1]):
                raise ValueError('Executed control differs from the issued queue')
            if activity_id is not None:
                action = np.asarray(step.get('executed_action'))
                if action.shape != (1, 8) or not np.isfinite(action).all():
                    raise ValueError('Expected one finite environment-unit control per step')
                raw_actions.append(action.copy())
                raw_success[raw] = int(observed.item())
            if first_hit_raw is None and observed.item():
                first_hit_raw = raw
        binding = {}
        if activity_id is not None:
            actions = np.stack(raw_actions, axis=1) if raw_actions else np.empty((1, 0, 8))
            binding = dict(activity_id=activity_id, raw_actions=actions, raw_success=raw_success)
        if first_hit_raw is not None:
            hit = category_from_first_hit(first_hit_raw, root_raw=root_raw, horizon_blocks=h)
            return cls(root, plan.copy(), followed, hit.category, hit.category, **binding)
        # No observed hit: only *complete* followed blocks rule out a category.
        return cls(root, plan.copy(), followed, followed//5 + 1, h + 1, **binding)

    def nll(self, distribution):
        """Score the coarsened law through the last completely observed native block.

        A hit inside a partial block establishes success logically. Using such
        positives alone to supervise that block would select on the outcome.
        Both hits and misses in a partial block use the same complete-block cutoff.
        """
        h = self.plan.shape[1]
        through = self.followed_controls // 5
        if distribution.log_probs.shape not in ((1, 1, h+2), (1, 1, through+2)):
            raise ValueError('Expected the issued horizon or its observed native prefix')
        if self.earliest_category == self.latest_category and self.earliest_category <= through:
            return -distribution.log_probs[..., self.earliest_category]
        return -distribution.log_survival[..., through]


def paired_issued_plan_loss(pilot, ep, first, evidence, *, arm='full'):
    """Actual and replaced-gain losses for the same issued plan and verified observations."""
    plan = torch.as_tensor(evidence.plan, device=ep['goal'].device, dtype=ep['goal'].dtype)
    laws = paired_plan_distributions(pilot, ep, first, evidence.root, plan, arm=arm,
                                     through_blocks=evidence.followed_controls // 5)
    return {name: evidence.nll(dist) for name, dist in laws.items()}


def paired_same_deadline_scores(pilot, ep, evidence, *, arm='full'):
    """Two-block issued forecast and midpoint revision of the same binary event.

    The binding ID identifies both the real recording and its declared goal;
    the caller must obtain images and logs from that recording. Dense verified
    controls/labels are checked here, never given to Prepare. Only sources up
    to the midpoint and the issued first two blocks enter prediction. For r>=1,
    paired_receipt_roots replaces only first receipt r -> midpoint r+1 gain.
    The actual old state/context remain shared; a committed-state query may
    differ only downstream of the midpoint received token. At raw0 there is no
    prior real receipt, so identical post/replaced outputs are a negative control.
    Scores are returned separately, without imposing extra read-point weights.
    """
    if not isinstance(evidence, IssuedPlanEvidence):
        raise TypeError('Expected verified IssuedPlanEvidence')
    root = evidence.root
    if type(root) is not int or not 0 <= root <= 68 or evidence.followed_controls < 10:
        raise ValueError('Need two completely executed issued blocks within raw350')
    if arm != 'full' and arm not in MATCHED_ARMS:
        raise ValueError('Choose full or an existing matched reception arm')
    if (not isinstance(evidence.activity_id, str) or not evidence.activity_id
            or ep.get('activity_id') != evidence.activity_id):
        raise ValueError('Bind the same actual recording and declared goal with activity_id')
    goal, packed = ep['goal'], ep['packed']
    mid, deadline_raw = root+1, 5*(root+2)
    observed_raw = 5*root + evidence.followed_controls
    if (goal.shape != (1, 256) or not callable(getattr(pilot, 'first_arrival_head', None))
            or packed.ndim != 3 or packed.shape[0] != 1 or packed.shape[2] != 40
            or packed.shape[1] < mid or len(ep['src']) <= mid):
        raise ValueError('Need the real RGB-goal prefix through the midpoint')
    if (evidence.raw_actions is None or evidence.raw_success is None
            or evidence.raw_actions.shape != (1, observed_raw, 8)
            or evidence.raw_success.shape != (observed_raw+1,)
            or not np.isfinite(evidence.raw_actions[:, :deadline_raw]).all()
            or not np.isin(evidence.raw_success[:deadline_raw+1], (0, 1)).all()):
        raise ValueError('Need the bound dense executed controls and official labels through the deadline')
    plan = torch.as_tensor(evidence.plan, device=goal.device, dtype=goal.dtype)
    if (plan.ndim != 3 or plan.shape[0] != 1 or plan.shape[2] != 40 or plan.shape[1] < 2
            or not bool(torch.isfinite(plan[:, :2]).all())):
        raise ValueError('Need the first two finite normalized blocks of the issued plan')
    # This is an action-unit/binding check, not a predictive use of later controls.
    raw = torch.as_tensor(evidence.raw_actions[:, :deadline_raw], device=goal.device, dtype=goal.dtype)
    actual = pilot.host.pack_actions(raw)
    tolerance = 8*torch.finfo(actual.dtype).eps
    if (actual.shape != (1, root+2, 40)
            or not torch.allclose(packed[:, :mid], actual[:, :mid], rtol=tolerance, atol=tolerance)
            or not torch.allclose(plan[:, :2], actual[:, root:root+2], rtol=tolerance, atol=tolerance)):
        raise ValueError('Episode/issued controls differ or mix normalized and environment action units')
    prefix = dict(ep, src=ep['src'][:mid+1], packed=packed[:, :mid])

    def actual_root(j):
        if j == 0:
            return prefix['src'][0].base
        if arm == 'full':
            return pilot.replay(prefix, j, goal)[1]
        comparison = 'history' if arm in MATCHED_HISTORY_ARMS else 'goal'
        return next(pilot.iter_matched_factual_roots(prefix, (j,), goal,
                    comparison=comparison, single_arm=arm))[1][arm]

    pre_root = actual_root(root)
    if root:
        roots = pilot.paired_receipt_roots(prefix, root, mid, goal, arm=arm)
    else:
        post = actual_root(mid)
        roots = dict(factual=post, replaced_gain=post)
    laws = dict(pre=read(pilot.first_arrival_head, predicted_path(pilot, pre_root, plan[:, :2]), prefix, root))
    for name, z in roots.items():
        laws['post' if name == 'factual' else 'replaced'] = read(pilot.first_arrival_head,
            predicted_path(pilot, z, plan[:, 1:2]), prefix, mid)
    failed = goal.new_tensor([[float(not evidence.raw_success[1:deadline_raw+1].any())]])
    result = dict(activity_id=evidence.activity_id, root=root, midpoint_root=mid,
                  deadline_raw=deadline_raw, path_available=root > 0, failed_by_deadline=failed,
                  settled_by_issue=bool(evidence.raw_success[1:5*root+1].any()),
                  settled_by_midpoint=bool(evidence.raw_success[1:5*mid+1].any()))
    for name, law in laws.items():
        failure = law.terminal_survival
        log_success = torch.logsumexp(law.log_probs[..., :-1], -1)
        result[name+'_failure'] = failure
        result[name+'_brier'] = (failure-failed).square()
        result[name+'_nll'] = torch.where(failed.bool(), -law.terminal_log_survival, -log_success)
    return result


def matched_goal_first_arrival_loss(pilot, ep, root, *, success_prefix=None, issued=None, receipt_index=None):
    """Score where the declared goal enters perception on one factual prefix.

    With only ordinary experience, score the deployed root probability of an
    actual hit by now. With a plan issued in the same activity, score its
    verified executed prefix. Both queries use the real goal. Target data
    never enter reception. Returns one absolute loss per arm.
    """
    if type(root) is not int or not 0 <= root <= 70 or ep["goal"].shape != (1, 256):
        raise ValueError("Expected a native activity root and one declared RGB goal")
    if not callable(getattr(pilot, "first_arrival_head", None)):
        raise ValueError("Expected the deployed first_arrival consumer")
    if (issued is None) == (success_prefix is None):
        raise ValueError("Supply either the dense success prefix or evidence for the issued plan")
    if issued is None:
        observed = np.asarray(success_prefix)
        if observed.shape != (5*root+1,) or not np.isin(observed, (0, 1)).all():
            raise ValueError("Need the binary official stream through this root, including reset")
        # At horizon zero the two categories are already hit and not yet hit.
        label = torch.tensor([[int(not observed[1:].any())]], device=ep["goal"].device)
    else:
        if not isinstance(issued, IssuedPlanEvidence) or issued.root != root:
            raise ValueError("Expected verified evidence from the same issued root")
        through = issued.followed_controls // 5
        actions = torch.as_tensor(issued.plan[:, :through], device=ep["goal"].device, dtype=ep["goal"].dtype)

    roots = pilot.matched_factual_roots(ep, root, ep["goal"], comparison="goal", receipt_index=receipt_index)
    losses = {}
    for arm, z in roots.items():
        path = z[:, None, None, :] if issued is None else predicted_path(pilot, z, actions)
        law = read(pilot.first_arrival_head, path, ep, root)
        losses[arm] = law.nll(label, reduction="none") if issued is None else issued.nll(law)
    return losses


def matched_observed_block_scores(pilot, ep, raw_success, *, roots=None, comparison="goal", receipt_index=None,
                                  single_arm=None):
    """Teach actual arrival-by-now and arrival-during-the-acknowledged-block.

    At root j, the root read can see facts through raw 5*j. The next hazard
    also sees the following five executed commands. Its score is assessed
    only for episodes still at risk at j. Neither score reads the next image
    or success flags as model inputs. No issued candidate is assumed.
    Each arm returns chronological, unreduced root_nll and block_nll vectors.
    """
    roots = tuple(range(70) if roots is None else roots)
    if not roots or any(type(j) is not int or not 0 <= j < 70 for j in roots):
        raise ValueError("Expected at least one native root in 0..69 with a following real block")
    if any(s >= t for s, t in zip(roots, roots[1:])):
        raise ValueError("Expected strictly increasing roots")
    stop = roots[-1] + 1
    goal, packed = ep["goal"], ep["packed"]
    if (goal.shape != (1, 256) or not callable(getattr(pilot, "first_arrival_head", None))
            or packed.ndim != 3 or packed.shape[0] != 1 or packed.shape[-1] != 40
            or packed.shape[1] < stop or not bool(torch.isfinite(packed[:, :stop]).all())):
        raise ValueError("Need the original RGB goal, its consumer and the executed control blocks")
    observed = np.asarray(raw_success)
    if observed.ndim != 1 or not 5*stop < len(observed) <= 351:
        raise ValueError("Need dense official success from reset through the last scored block")
    observed = observed[:5*stop+1]
    if not np.isin(observed, (0, 1)).all():
        raise ValueError("Expected binary official success flags")
    indices = np.flatnonzero(observed[1:])
    first = int(indices[0])+1 if len(indices) else None
    rows = defaultdict(lambda: {"root_nll": [], "block_nll": []})
    paired_roots = pilot.iter_matched_factual_roots(ep, roots, goal, comparison=comparison,
                                                   receipt_index=receipt_index, single_arm=single_arm)
    for j, by_arm in paired_roots:
        block = packed[:, j:j+1]
        already = first is not None and first <= 5*j
        arrives = first is not None and 5*j < first <= 5*(j+1)
        for arm, z in by_arm.items():
            law = read(pilot.first_arrival_head, predicted_path(pilot, z, block), ep, j)
            if already:
                root_nll = -law.log_probs[..., 0]
                block_nll = torch.zeros_like(root_nll)
            else:
                root_nll = -law.log_survival[..., 0]
                hazard_logit = law.logits[..., 1]
                block_nll = torch.nn.functional.softplus(-hazard_logit if arrives else hazard_logit)
            rows[arm]["root_nll"].append(root_nll.squeeze())
            rows[arm]["block_nll"].append(block_nll.squeeze())
    return {arm: {kind: torch.stack(terms) for kind, terms in scores.items()} for arm, scores in rows.items()}


def matched_observed_interval_nll(pilot, ep, raw_success, *, start_root=0, end_root=70,
                                  comparison="goal", receipt_index=None):
    """One sequential score for a declared interval of an actual activity.

    Score the initial hit status once (known false at reset), then each next
    executed block only while the original goal is still at risk. The hazard
    uses the latest public prefix and the block's recorded controls.
    """
    if type(start_root) is not int or type(end_root) is not int or not 0 <= start_root < end_root <= 70:
        raise ValueError("Expected native interval 0 <= start_root < end_root <= 70")
    rows = matched_observed_block_scores(pilot, ep, raw_success, roots=range(start_root, end_root),
                                         comparison=comparison, receipt_index=receipt_index)
    losses = {}
    for arm, scores in rows.items():
        loss = scores["block_nll"].sum()
        if start_root > 0:
            loss = loss + scores["root_nll"][0]
        losses[arm] = loss
    return losses


def categories(first, root, device):
    idx = category_from_first_hit(first, root_raw=5*root, horizon_blocks=horizon(root)).category
    return torch.tensor([[idx]], dtype=torch.long, device=device)


def future_targets(first, root, ref):
    clocks = (torch.arange(horizon(root)+1, device=ref.device) + root) * 5
    return ((clocks >= first) if first is not None else torch.zeros_like(clocks)).to(ref.dtype)


def late_features(ep, j, cdf):
    return torch.stack((torch.ones_like(cdf), cdf, torch.full_like(cdf, j/70),
                        torch.arange(len(cdf), device=cdf.device, dtype=cdf.dtype)/70,
                        ep["distance"][j].expand_as(cdf), ep["distance"][:j+1].min().expand_as(cdf)), -1)


def calibrate(pilot, records, hits):
    head = pilot.first_arrival_head
    saved = []
    with torch.no_grad():
        for e in CALIBRATE:
            ep = records[e]
            paths = predictions(pilot, ep, {j:ep["src"][j].base for j in ROOTS})
            for j,(path, _) in paths.items():
                y = categories(hits[e], j, path.device)
                saved.append((e, j, path.detach(), y))
        labels = [(int(y.item()), horizon(j)) for _,j,_,y in saved]
        later_roots = [int(y.item()) for _, j, _, y in saved if j > 0]
        root_rate = (sum(y == 0 for y in later_roots) + .5)/(len(later_roots) + 1)
        future_rate = (sum(0 < y <= h for y,h in labels) + .5)/(sum(min(y,h) for y,h in labels) + 1)
        head.linear.weight.zero_()
        head.linear.bias.fill_(math.log(future_rate/(1-future_rate)))
        head.linear.weight[0,-1] = math.log(root_rate/(1-root_rate)) - head.linear.bias.item()
    head.requires_grad_(True)
    opt = torch.optim.Adam(head.parameters(), lr=1e-4)
    for step in range(32):
        opt.zero_grad(set_to_none=True)
        loss = torch.stack([read(head, path, records[e], j).nll(y) for e,j,path,y in saved]).mean()
        loss.backward()
        opt.step()
        append(OUT/"calibration.jsonl", dict(step=step+1, nll=loss.item()))
    head.requires_grad_(False)
    with torch.no_grad():
        xs, ys = [], []
        for e,j,path,_ in saved:
            cdf = read(head, path, records[e], j).cdf.flatten()
            xs.append(late_features(records[e],j,cdf).double().cpu().numpy())
            ys.append(future_targets(hits[e],j,cdf).double().cpu().numpy())
        weights, fit = minimum_norm_fit(np.concatenate(xs),np.concatenate(ys))
    (OUT/"late_fit.json").write_text(json.dumps(dict(episodes=CALIBRATE, weights=weights.tolist(),
        fit=fit, root_rate=root_rate, conditional_block_rate=future_rate), indent=2))
    return torch.as_tensor(weights, device=pilot.host.device, dtype=torch.float64)


def committed(pilot, ep, *, controls=False, other_goal=None):
    state = pilot.receiver.initial(1, pilot.host.device)
    goals = ep["goal"]
    roots = {0:ep["src"][0].base}
    deleted, swapped = dict(roots), dict(roots)
    gains = {}
    for j in range(1,max(ROOTS)+1):
        prior = state
        state,z,gain = pilot.commit(prior,ep,j,goals)
        if j == 1:
            first_state = state.value
        if j in ROOTS:
            roots[j], gains[j] = z, gain
            if controls:
                empty = pilot.receiver.initial(1, pilot.host.device)
                _,deleted[j],_ = pilot.commit(empty,ep,j,goals)
                _,swapped[j],_ = pilot.commit(prior,ep,j,other_goal)
    return roots, deleted, swapped, first_state, gains


def score_path(pilot, ep, j, path, base, first, nuisance):
    dist = read(pilot.first_arrival_head,path,ep,j)
    cdf = dist.cdf.flatten()
    truth = future_targets(first,j,cdf)
    late = (late_features(ep,j,base).double() @ nuisance).to(cdf)
    law_loss = native_innovation_training_loss(cdf,base,truth,late)
    return dist, truth, late, law_loss


def train_episode(pilot,ep,first,nuisance):
    roots,_,_,initial,gains = committed(pilot,ep)
    paths = predictions(pilot,ep,roots)
    with torch.no_grad():
        baseline = predictions(pilot,ep,{j:ep["src"][j].base for j in ROOTS})
    losses = []
    for j in ROOTS:
        ordinary = read(pilot.first_arrival_head,baseline[j][0],ep,j).cdf.flatten().detach()
        losses.append(score_path(pilot,ep,j,paths[j][0],ordinary,first,nuisance)[3])
    loss = torch.stack(losses).mean()
    credit = torch.autograd.grad(loss,(initial,gains[ROOTS[-1]]),retain_graph=True)
    loss.backward()
    return dict(loss=loss.item(),first_state_gradient=credit[0].norm().item(),
                last_gain_gradient=credit[1].norm().item())


def evaluate(pilot,records,hits,nuisance):
    for idx,e in enumerate(DEV):
        ep = records[e]
        with torch.no_grad():
            other = records[DEV[idx ^ 1]]["goal"]
            roots,deleted,swapped,_,gains = committed(pilot,ep,controls=True,other_goal=other)
            arms = dict(no_prep={j:ep["src"][j].base for j in ROOTS},
                        full=roots,clear_old_state=deleted,swapped_goal=swapped)
            # Recompute each prefix afresh, with its true chronological goal and receipt clock.
            late = {}
            for j in ROOTS:
                late[j] = pilot.replay(ep,j,ep["goal"])[1] if j else ep["src"][0].base
                torch.testing.assert_close(late[j],roots[j],rtol=0,atol=0)
            arms["exact_late"] = late
            paths = {name:predictions(pilot,ep,start) for name,start in arms.items()}
            for j in ROOTS:
                base = read(pilot.first_arrival_head,paths["no_prep"][j][0],ep,j).cdf.flatten()
                row = dict(episode=e,raw=j*5,horizon=horizon(j),first_hit=hits[e],
                    label=int(categories(hits[e],j,base.device).item()),
                    gain_norm=gains[j].norm().item() if j else 0., arms={})
                for name,path in paths.items():
                    dist,target,m,loss = score_path(pilot,ep,j,path[j][0],base,hits[e],nuisance)
                    q = dist.cdf.flatten()
                    row["arms"][name] = dict(cdf=q.tolist(),nll=dist.nll(categories(hits[e],j,q.device)).item(),
                        cumulative_brier=(q-target).square().mean().item(),innovation=loss.item(),
                        planner_cost=dist.terminal_log_survival.exp().item())
                    row["target"] = target.tolist()
                    row["late_reference"] = m.tolist()
                if row["arms"]["full"] != row["arms"]["exact_late"]:
                    raise AssertionError("Equal chronological replay changed downstream distribution")
                append(OUT/"development.jsonl",row)
        # Direct query gradient of the actual planned quantity on each held-out episode.
        j = ROOTS[1]
        for arm in ("full","no_prep"):
            path,actions = predictions(pilot,ep,{j:arms[arm][j]},action_grad=True)[j]
            cost = read(pilot.first_arrival_head,path,ep,j).terminal_log_survival.exp().sum()
            grad, = torch.autograd.grad(cost, actions)
            append(OUT/"action_gradients.jsonl",dict(episode=e,root=5*j,arm=arm,
                   expected_failure=cost.item(),action_gradient_norm=grad.norm().item()))


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.75)
    start = time.perf_counter()
    pilot = make_pilot("cuda")
    OUT.mkdir(exist_ok=False)
    with h5py.File(DATA) as data, sdpa_kernel(SDPBackend.MATH):
        if not data.attrs["complete"] or set(data["episodes"]) != {str(i) for i in (*CALIBRATE,*LEARN,*DEV)}:
            raise ValueError("Panel differs from the locked episode split")
        with torch.no_grad():
            records = {e:public_episode(pilot.host,data[f"episodes/{e}"]) for e in (*CALIBRATE,*LEARN)}
            hits = {e:first_hit(data[f"episodes/{e}"]) for e in records}
        nuisance = calibrate(pilot,records,hits)
        for e in CALIBRATE:
            del records[e]
        pilot.receiver.requires_grad_(True)
        opt = torch.optim.Adam(pilot.receiver.parameters(),lr=1e-4)
        for e in LEARN:
            opt.zero_grad(set_to_none=True)
            row = train_episode(pilot,records.pop(e),hits[e],nuisance)
            norm = torch.nn.utils.clip_grad_norm_(pilot.receiver.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            append(OUT/"training.jsonl",dict(episode=e,gradient_before_clip=norm.item(),**row))
            print("Completed receiver update",e,flush=True)
        torch.save(dict(receiver=pilot.receiver.state_dict(),head=pilot.first_arrival_head.state_dict()),OUT/"trained.pt")
        pilot.requires_grad_(False)
        records = {e:public_episode(pilot.host,data[f"episodes/{e}"]) for e in DEV}
        evaluate(pilot,records,{e:first_hit(data[f"episodes/{e}"]) for e in DEV},nuisance)
    (OUT/"run.json").write_text(json.dumps(dict(complete=True,calibration=CALIBRATE,receiver_fit=LEARN,
        development=DEV,raw_roots=[5*j for j in ROOTS],seconds=time.perf_counter()-start,
        peak_cuda_reserved=torch.cuda.max_memory_reserved()),indent=2))


if __name__ == "__main__":
    main()
