"""One finite factual report for the two trained matched reception programs.

This CLI does not train, select checkpoints, or create physical trajectories.
Original and paired-goal events remain separate. The next-block scores condition
on recorded controls; they are not forecasts of a previously issued open plan.
"""
import argparse
from collections import defaultdict
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn import functional as F

from first_arrival import FirstArrivalHead, category_from_first_hit
from learn_factual import BUDGET, MATCHED_HISTORY_ARMS
from learn_first_arrival import predicted_path, read


BLOCK = FirstArrivalHead.ACTION_BLOCK
ROOTS = tuple(range(BUDGET // BLOCK))
FIRST_RECEIPTS = (1, 18, 36, 53)
KINDS = ('original', 'paired')
METRICS = ('nll', 'root_nll', 'block_nll', 'brier')


def event_categories(raw_success):
    flags = np.asarray(raw_success)
    if flags.shape != (BUDGET + 1,) or not np.isin(flags, (0, 1)).all():
        raise ValueError('Need binary raw success at all 351 original controls/states')
    hits = np.flatnonzero(flags[1:])
    first = int(hits[0] + 1) if len(hits) else None
    return [category_from_first_hit(first, root_raw=BLOCK*j, horizon_blocks=1).category for j in ROOTS]


def fit_clock(cases, fit_episodes):
    """Pool equally weighted fit episodes/goals; goal provenance is not input."""
    counts = np.zeros((len(ROOTS), 3), dtype=np.int64)
    case_counts = dict.fromkeys(KINDS, 0)
    for kind, labels in cases:
        if kind not in KINDS:
            raise ValueError('Goal kind must be original or paired')
        categories = event_categories(labels)
        counts[np.arange(len(ROOTS)), categories] += 1
        case_counts[kind] += 1
    if any(number != len(fit_episodes) for number in case_counts.values()):
        raise ValueError('Need each fit episode exactly once per goal kind for an equally weighted clock')
    clocks = []
    for j, (already, hit, absent) in enumerate(counts):
        p = 0. if j == 0 else (already + .5) / (already + hit + absent + 1.)
        h = (hit + .5) / (hit + absent + 1.)
        clocks.append(dict(counts=[int(already), int(hit), int(absent)],
                           root_probability=float(p), conditional_hazard=float(h)))
    return dict(method='Bernoulli Krichevsky-Trofimov half-count for root and at-risk hazard; raw0 root=0 exactly',
                inputs=['root_clock'], pooling='all fit physical episodes and their two goals equally weighted',
                fit_episodes=list(fit_episodes), cases=case_counts, by_root=clocks)


def clock_score(clock, kind, root, category):
    if kind not in KINDS:
        raise ValueError('Goal kind is a report group, not a clock input')
    values = clock['by_root'][root]
    p, h = values['root_probability'], values['conditional_hazard']
    probabilities = [p, (1-p)*h, (1-p)*(1-h)]
    root_nll = -math.log(p) if category == 0 else -math.log1p(-p)
    block_nll = 0. if category == 0 else -math.log(h if category == 1 else 1-h)
    return dict(category=category, probabilities=probabilities, root_probability=p, conditional_hazard=h,
                root_nll=root_nll, block_nll=block_nll, nll=root_nll+block_nll,
                brier=sum((x-float(c == category))**2 for c, x in enumerate(probabilities)))


@torch.no_grad()
def score_distribution(distribution, category):
    if distribution.log_probs.shape != (1, 1, 3) or distribution.logits.shape != (1, 1, 2):
        raise ValueError('Expected one root plus one actual five-control block')
    probabilities = distribution.probabilities[0, 0]
    if category == 0:
        root_nll = -distribution.log_probs[0, 0, 0]
        block_nll = torch.zeros_like(root_nll)
    else:
        root_nll = -distribution.log_survival[0, 0, 0]
        logit = distribution.logits[0, 0, 1]
        block_nll = F.softplus(-logit if category == 1 else logit)
    values = dict(category=category, probabilities=probabilities.detach().cpu().tolist(),
                  root_probability=float(probabilities[0]),
                  conditional_hazard=float(distribution.logits[0, 0, 1].sigmoid()),
                  root_nll=float(root_nll), block_nll=float(block_nll),
                  nll=float(root_nll+block_nll),
                  brier=float((probabilities-F.one_hot(torch.tensor(category, device=probabilities.device), 3)).square().sum()))
    if not all(math.isfinite(values[key]) for key in METRICS):
        raise ValueError('Nonfinite proper score; no clipping or fallback is applied')
    return values


def query_root(pilot, z, prestate, state):
    options = {'committed_state': state} if pilot.matched_query_state == 'committed' else {}
    return pilot.matched_query_root(z, prestate, **options)


@torch.no_grad()
def evaluate_case(pilot, ep, labels, arm):
    """Stream one trained program once; the literal-zero control has no S read."""
    if arm not in MATCHED_HISTORY_ARMS or pilot.matched_query_state != 'committed':
        raise ValueError('This report requires the declared committed history comparison')
    if len(ep['src']) != len(ROOTS)+1 or ep['packed'].shape != (1, len(ROOTS), 40):
        raise ValueError('Expected all 71 real frames and 70 complete native action blocks')
    categories = event_categories(labels)
    state = pilot.receiver.initial(1, pilot.host.device)
    rows = []
    for j in ROOTS:
        if j == 0:
            z = ep['src'][0].base
        else:
            prior = state
            state, received, _ = pilot.commit(prior, ep, j, ep['goal'], arm=arm)
            z = query_root(pilot, received, prior, state)
        block = ep['packed'][:, j:j+1]
        for program, value in ((arm, z), ('zero_write', ep['src'][j].base)):
            law = read(pilot.first_arrival_head, predicted_path(pilot, value, block), ep, j)
            rows.append(dict(root=j, raw_root=BLOCK*j, program=program,
                             **score_distribution(law, categories[j])))
    return rows


def tensor_list(value):
    return value.detach().cpu().reshape(-1).tolist()


@torch.no_grad()
def paired_diagnostics(pilot, ep, labels, arm):
    categories = event_categories(labels)
    rows = []
    for first in FIRST_RECEIPTS:
        root = first + 1
        roots, detail = pilot.paired_receipt_roots(ep, first, root, ep['goal'], arm=arm,
                                                  return_diagnostics=True)
        gains, received = detail['second_gain'], detail['second_received']
        gain_delta = gains['factual']-gains['replaced_gain']
        received_delta = received['factual']-received['replaced_gain']
        # The query immediately follows the second receipt. Mix only its two
        # downstream inputs; every factual commit in each replay stays intact.
        history = detail['query_history']
        query_inputs = dict(roots)
        query_inputs['restore_visual'] = query_root(pilot, received['factual'], *history['replaced_gain'])
        query_inputs['restore_state'] = query_root(pilot, received['replaced_gain'], *history['factual'])
        scores = {}
        for name, z in query_inputs.items():
            law = read(pilot.first_arrival_head, predicted_path(pilot, z, ep['packed'][:, root:root+1]), ep, root)
            scores[name] = score_distribution(law, categories[root])
        baseline = scores['replaced_gain']['nll']
        total = baseline - scores['factual']['nll']
        visual = baseline - scores['restore_visual']['nll']
        state = baseline - scores['restore_state']['nll']
        rows.append(dict(first_receipt=first, second_receipt=root, raw_second=BLOCK*root,
            same_second_observation=True, category=categories[root],
            gain={name: tensor_list(value) for name, value in gains.items()},
            gain_delta_l2=float(gain_delta.norm()), gain_delta_max=float(gain_delta.abs().max()),
            second_received_delta=tensor_list(received_delta),
            second_received_delta_l2=float(received_delta.norm()),
            query_root_delta_l2=float((roots['factual']-roots['replaced_gain']).norm()),
            scores=scores,
            nll_reduction=dict(visual=visual, state=state, interaction=total-visual-state),
            replaced_minus_factual={key: scores['replaced_gain'][key]-scores['factual'][key] for key in METRICS}))
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['model_arm'], row['program'], row['kind'], row['episode'], row['partner_episode'])].append(row)
    episodes = []
    for (model, program, kind, episode, partner), values in sorted(groups.items()):
        if sorted(row['root'] for row in values) != list(ROOTS):
            raise ValueError('Every episode/goal/program must retain all 70 roots exactly once')
        episodes.append(dict(model_arm=model, program=program, kind=kind, episode=episode,
            partner_episode=partner, goal_episode=episode if kind == 'original' else partner,
            roots=len(values), category_counts=[sum(r['category'] == c for r in values) for c in range(3)],
            **{key: float(np.mean([r[key] for r in values])) for key in METRICS}))
    aggregate = defaultdict(list)
    pairs = defaultdict(list)
    for row in episodes:
        aggregate[(row['model_arm'], row['program'], row['kind'])].append(row)
        pair = tuple(sorted((row['episode'], row['partner_episode'])))
        pairs[(row['model_arm'], row['program'], row['kind'], pair)].append(row)
    def means(values):
        return {key: float(np.mean([r[key] for r in values])) for key in METRICS}
    overall = [dict(model_arm=model, program=program, kind=kind, episodes=len(values), **means(values))
               for (model, program, kind), values in sorted(aggregate.items())]
    exchange_pairs = [dict(model_arm=model, program=program, kind=kind, pair=list(pair),
                            episodes=[r['episode'] for r in values], **means(values))
                      for (model, program, kind, pair), values in sorted(pairs.items())]
    lookup = {(r['model_arm'], r['program'], r['kind'], r['episode']): r for r in episodes}
    contrasts = []
    for early in episodes:
        if early['program'] != 'matched_early':
            continue
        kind, episode = early['kind'], early['episode']
        late = lookup[('matched_late', 'matched_late', kind, episode)]
        contrasts.append(dict(kind=kind, episode=episode, partner_episode=early['partner_episode'],
                              goal_episode=early['goal_episode'],
                              late_minus_early={key: late[key]-early[key] for key in METRICS}))
    by_episode, by_pair = defaultdict(list), defaultdict(list)
    for row in contrasts:
        by_episode[row['episode']].append(row)
        by_pair[tuple(sorted((row['episode'], row['partner_episode'])))].append(row)
    def contrast_means(values):
        return {key: float(np.mean([r['late_minus_early'][key] for r in values])) for key in METRICS}
    episode_goal_pairs = [dict(episode=episode, goal_episodes=sorted(r['goal_episode'] for r in values),
                               late_minus_early=contrast_means(values))
                          for episode, values in sorted(by_episode.items())]
    goal_pairs = [dict(pair=list(pair), physical_episodes=sorted({r['episode'] for r in values}),
                       goal_cases=len(values), late_minus_early=contrast_means(values))
                  for pair, values in sorted(by_pair.items())]
    coverage = []
    for kind in KINDS:
        values = [r for r in episodes if r['program'] == 'matched_early' and r['kind'] == kind]
        coverage.append(dict(kind=kind, physical_episodes=len(values), roots=sum(r['roots'] for r in values),
            episodes_ever_hit=sum(r['category_counts'][0]+r['category_counts'][1] > 0 for r in values),
            category_counts=[sum(r['category_counts'][c] for r in values) for c in range(3)]))
    return dict(episode_means=episodes, episode_equal_means=overall, exchange_pairs=exchange_pairs,
                trained_arm_contrasts=contrasts, episode_goal_pair_contrasts=episode_goal_pairs,
                exchange_pair_contrasts=goal_pairs, coverage_by_kind=coverage)


def summarize_diagnostics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['model_arm'], row['kind'], row['first_receipt'])].append(row)
    return [dict(model_arm=arm, kind=kind, first_receipt=first, physical_episodes=len(values),
            category_counts=[sum(r['category'] == c for r in values) for c in range(3)],
            gain_delta_l2_mean=float(np.mean([r['gain_delta_l2'] for r in values])),
            second_received_delta_l2_mean=float(np.mean([r['second_received_delta_l2'] for r in values])),
            query_root_delta_l2_mean=float(np.mean([r['query_root_delta_l2'] for r in values])),
            nll_reduction={key: float(np.mean([r['nll_reduction'][key] for r in values]))
                           for key in ('visual', 'state', 'interaction')},
            replaced_minus_factual={key: float(np.mean([r['replaced_minus_factual'][key] for r in values]))
                                    for key in METRICS})
            for (arm, kind, first), values in sorted(groups.items())]


def markdown_report(report):
    lines = ['# Matched factual reception report', '',
        'One finite report of two separately trained programs on the same recorded activities. '
        'Each original/paired goal and each physical episode is retained. Positive late-minus-early NLL favors early.', '',
        '| Goal | Model | Program | Episodes | NLL | Root NLL | Block NLL | Three-class Brier |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for row in report['summary']['episode_equal_means']:
        lines.append(f"| {row['kind']} | {row['model_arm']} | {row['program']} | {row['episodes']} | "
                     f"{row['nll']:.8f} | {row['root_nll']:.8f} | {row['block_nll']:.8f} | {row['brier']:.8f} |")
    lines += ['', 'Three-class counts are [already hit, first hit in next block, still absent].', '',
        '| Goal | Physical episodes | Episodes ever hit | Roots | Class counts |',
        '|---|---:|---:|---:|---|']
    for row in report['summary']['coverage_by_kind']:
        lines.append(f"| {row['kind']} | {row['physical_episodes']} | {row['episodes_ever_hit']} | {row['roots']} | {row['category_counts']} |")
    lookup = {(r['program'], r['kind'], r['episode']): r for r in report['summary']['episode_means']
              if r['program'] in MATCHED_HISTORY_ARMS}
    lines += ['', '| Episode | Goal kind | Goal source | Early NLL | Late NLL | Late − early | Root difference | Block difference |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in report['summary']['trained_arm_contrasts']:
        early = lookup[('matched_early', row['kind'], row['episode'])]
        late = lookup[('matched_late', row['kind'], row['episode'])]
        diff = row['late_minus_early']
        lines.append(f"| {row['episode']} | {row['kind']} | {row['goal_episode']} | {early['nll']:.8f} | "
            f"{late['nll']:.8f} | {diff['nll']:+.8f} | {diff['root_nll']:+.8f} | {diff['block_nll']:+.8f} |")
    lines += ['', 'Exchange-pair differences average both physical episodes and both goal cases equally.', '',
        '| Goal-source pair | Physical episodes | Goal cases | Late − early NLL | Root difference | Block difference |',
        '|---|---|---:|---:|---:|---:|']
    for row in report['summary']['exchange_pair_contrasts']:
        diff = row['late_minus_early']
        lines.append(f"| {row['pair']} | {row['physical_episodes']} | {row['goal_cases']} | {diff['nll']:+.8f} | "
                     f"{diff['root_nll']:+.8f} | {diff['block_nll']:+.8f} |")
    lines += ['', 'Two-receipt differences below are averaged over the retained physical episodes; '
        'positive score difference favors the factual second gain.', '',
        '| Model | Goal | First receipt | Gain difference L2 | Received difference L2 | Query-root difference L2 | Replaced − factual NLL |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in report['intervention_summary']:
        lines.append(f"| {row['model_arm']} | {row['kind']} | {row['first_receipt']} | {row['gain_delta_l2_mean']:.8g} | "
            f"{row['second_received_delta_l2_mean']:.8g} | {row['query_root_delta_l2_mean']:.8g} | "
            f"{row['replaced_minus_factual']['nll']:+.8g} |")
    lines += ['', 'At the immediate query, restore the received visual token or the query-state input separately. '
        'Both come from the factual second gain. The interaction is the remaining change when both are restored. '
        'Positive values lower NLL relative to the replaced gain. Crossed inputs are internal interventions.', '',
        '| Model | Goal | First receipt | Visual only | State only | Interaction |',
        '|---|---|---:|---:|---:|---:|']
    for row in report['intervention_summary']:
        delta = row['nll_reduction']
        lines.append(f"| {row['model_arm']} | {row['kind']} | {row['first_receipt']} | "
                     f"{delta['visual']:+.8g} | {delta['state']:+.8g} | {delta['interaction']:+.8g} |")
    lines += ['', 'Per-episode baseline tables, Brier differences and all separate score components are in report.json. '
        'Individual scores are in rows.jsonl; four predeclared two-receipt interventions per goal/model are in paired_receipts.jsonl.', '',
        'The clock uses all fit episodes and both goals equally, with one prediction per clock shared by original/paired cases, '
        'and Bernoulli Krichevsky–Trofimov half-count root/risk-set estimates; '
        'raw0 already-hit probability is exactly zero. No dev/holdout statistic chooses the clock or a checkpoint. '
        'Literal zero_write uses the same adapted physical host and calibrated head, source.base directly, without an S query write.', '',
        'Public encoding and both programs use the same SDPBackend.MATH context as training and the native deployment.', '',
        'Root plus conditional-block NLL is a repeated-read proper three-class score, not a single joint trajectory likelihood. '
        'The next hazard conditions on recorded controls, which may include feedback; it is not a previously issued open-loop forecast. '
        'Paired-goal labels are retrospective labels of the same behavior, not trajectories generated under a different goal. '
        'Multiple roots and goals do not create independent physical episodes.', '',
        'The two-receipt comparison holds the second image and non-gain context fixed. '
        'Committed query state may differ only as a descendant of the second received z. '
        'Scores identify this internal path, not optimal early necessity, a unique causal attribution, or closed-loop success.']
    return '\n'.join(lines)+'\n'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, help='One frozen matched_reception learning directory')
    parser.add_argument('--split', choices=('dev', 'holdout'), default='dev')
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing reports are never overwritten')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError('Use a new report output; no report is overwritten or resumed implicitly')
    # These imports do not construct a host until the explicit CLI is executed.
    import h5py
    import matched_reception_data as data
    from learn_matched_reception import load_matched
    ids = tuple(data.DEV if args.split == 'dev' else data.HOLDOUT)
    source = Path(data.DATA if args.split == 'dev' else data.HOLDOUT_DATA)
    with h5py.File(data.DATA, 'r') as fit:
        data.validate_panel(fit, data.FIT)
        def fit_cases():
            for episode in data.FIT:
                partner = data.partner_episode_id(episode)
                cases = list(data.goal_labels(fit[f'episodes/{episode}'], fit[f'episodes/{partner}']))
                if sorted(kind for kind, _ in cases) != sorted(KINDS):
                    raise ValueError('Need both fit goals exactly once for every physical episode')
                yield from cases
        clock = fit_clock(fit_cases(), data.FIT)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(schema='matched_reception_report', status='started', split=args.split,
        source=str(source.resolve()), clock_source=str(Path(data.DATA).resolve()), episodes=list(ids),
        fit_episodes=list(data.FIT), run_dir=str(args.run_dir.resolve()), device=args.device,
        roots=list(ROOTS), first_receipts=list(FIRST_RECEIPTS), matched_query_state='committed',
        attention_backend='SDPBackend.MATH')
    write_json(args.output/'manifest.json', metadata)
    write_json(args.output/'clock_fit.json', clock)
    rows, interventions, model_metadata = [], [], {}
    try:
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
            for model_arm in MATCHED_HISTORY_ARMS:
                pilot = load_matched(args.device, model_arm, output_dir=args.run_dir)
                if (pilot.matched_query_state != 'committed' or
                        getattr(pilot, 'matched_reception_arm', None) != model_arm):
                    raise ValueError('Loader did not supply the declared trained arm and committed semantics')
                provenance = getattr(pilot, 'matched_reception_metadata', None)
                if (not isinstance(provenance, dict) or provenance.get('schema') != 'matched_reception'
                        or provenance.get('arm') != model_arm
                        or tuple(provenance.get('fit_episodes', ())) != tuple(data.FIT)):
                    raise ValueError('Checkpoint provenance must match the declared arm and fit-only panel')
                model_metadata[model_arm] = dict(provenance,
                    checkpoint_file=str((args.run_dir/f'{model_arm}.pt').resolve()))
                if len(model_metadata) == 2:
                    sources = [value['calibrated_head_source'] for value in model_metadata.values()]
                    if sources[0] != sources[1]:
                        raise ValueError('The two programs must use the same declared head calibration source')
                with h5py.File(source, 'r') as panel:
                    data.validate_panel(panel, ids)
                    for episode in ids:
                        partner = data.partner_episode_id(episode)
                        seen = []
                        for kind, ep, labels in data.goal_cases(pilot, panel[f'episodes/{episode}'], panel[f'episodes/{partner}']):
                            if kind not in KINDS or kind in seen:
                                raise ValueError('Expected one original and one paired goal per physical episode')
                            seen.append(kind)
                            fields = dict(model_arm=model_arm, kind=kind, episode=episode, partner_episode=partner,
                                          goal_episode=episode if kind == 'original' else partner)
                            rows.extend(dict(**fields, **row) for row in evaluate_case(pilot, ep, labels, model_arm))
                            interventions.extend(dict(**fields, **row) for row in paired_diagnostics(pilot, ep, labels, model_arm))
                            if model_arm == MATCHED_HISTORY_ARMS[0]:
                                rows.extend(dict(model_arm='shared', program='clock', kind=kind, episode=episode,
                                    partner_episode=partner, goal_episode=episode if kind == 'original' else partner,
                                    root=j, raw_root=BLOCK*j,
                                    **clock_score(clock, kind, j, category))
                                    for j, category in enumerate(event_categories(labels)))
                        if set(seen) != set(KINDS):
                            raise ValueError('Missing an original/paired goal')
                del pilot
                gc.collect()
        report = dict(metadata, status='complete', clock=clock, rows=len(rows),
                      interventions=len(interventions), summary=summarize(rows),
                      intervention_summary=summarize_diagnostics(interventions), models=model_metadata)
        for name, values in (('rows.jsonl', rows), ('paired_receipts.jsonl', interventions)):
            with (args.output/name).open('x', encoding='utf-8') as handle:
                for value in values:
                    handle.write(json.dumps(value, allow_nan=False)+'\n')
        write_json(args.output/'report.json', report)
        (args.output/'REPORT.md').write_text(markdown_report(report), encoding='utf-8')
        write_json(args.output/'manifest.json', dict(metadata, status='complete'))
    except Exception as error:
        write_json(args.output/'manifest.json', dict(metadata, status='failed', error=f'{type(error).__name__}: {error}'))
        raise
    return report


if __name__ == '__main__':
    main()
