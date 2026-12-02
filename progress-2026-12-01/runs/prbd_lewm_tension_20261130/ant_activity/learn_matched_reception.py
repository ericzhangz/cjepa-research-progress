"""Frozen paired reception fit; real training is explicit via --run.

Only FIT is opened by this entry point. Development and unseen evaluation
belong to their separate entry points. --self-test uses synthetic objects.
"""
import argparse
import json
from pathlib import Path
import time

import h5py
import numpy as np
import psutil
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from learn_factual import MATCHED_HISTORY_ARMS, append
from learn_first_arrival import make_pilot, matched_observed_block_scores
from matched_reception_data import DATA, FIT, DEV, HOLDOUT, goal_cases, partner_episode_id, validate_panel

HERE = Path(__file__).resolve().parent
OUT = HERE / 'original_goal_data/matched_reception_learning'
CALIBRATED_HEAD = HERE / 'original_goal_data/first_arrival_learning/trained.pt'
SEED = 0
LEARNING_RATE = 1e-4
CLIP_NORM = 1.


def cpu_state(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def trainable_parameters(pilot):
    return [*pilot.receiver.parameters(), *pilot.history_readout.parameters()]


def make_training_pilot(device):
    torch.manual_seed(SEED)
    pilot = make_pilot(device, matched_readout=True, matched_query_state='committed', load_receiver=False,
                       load_adapter=True)
    calibrated = torch.load(CALIBRATED_HEAD, weights_only=True, map_location=device)
    pilot.first_arrival_head.load_state_dict(calibrated['head'])
    pilot.eval().requires_grad_(False)
    pilot.receiver.requires_grad_(True)
    pilot.history_readout.requires_grad_(True)
    return pilot


def train_episode(pilot, arm, cases, optimizer):
    """One step from two equally weighted goals, with complete factual credit."""
    if arm not in MATCHED_HISTORY_ARMS or pilot.matched_query_state != 'committed':
        raise ValueError('Expected a matched history arm with committed query state')
    optimizer.zero_grad(set_to_none=True)
    rows = {}
    for kind, episode, labels in cases:
        if kind not in ('original', 'paired') or kind in rows:
            raise ValueError('Expected exactly the original and paired goal once each')
        scores = matched_observed_block_scores(pilot, episode, labels, comparison='history', single_arm=arm)
        selected = scores[arm]
        del scores
        root, block = selected['root_nll'], selected['block_nll']
        if root.shape != (70,) or block.shape != (70,):
            raise ValueError('The fixed activity must score all seventy actual blocks')
        loss = (root + block).mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite matched reception loss')
        (loss / 2).backward()
        rows[kind] = dict(root_nll_mean=root.detach().mean().item(),
                          block_nll_mean=block.detach().mean().item(), nll=loss.detach().item())
        del selected, root, block, loss
    if set(rows) != {'original', 'paired'}:
        raise ValueError('Both factual goal cases are required before the optimizer step')
    gradient = torch.nn.utils.clip_grad_norm_(trainable_parameters(pilot), CLIP_NORM, error_if_nonfinite=True)
    optimizer.step()
    return dict(cases=rows, nll=sum(row['nll'] for row in rows.values()) / 2,
                gradient_before_clip=gradient.item(), optimizer_updates=1, scored_roots=70)


def save_matched(pilot, arm, *, output_dir=OUT, updates=len(FIT)):
    """Save all learned/fixed adapters needed by the existing native host."""
    if arm not in MATCHED_HISTORY_ARMS or pilot.matched_query_state != 'committed':
        raise ValueError('Only the frozen committed history comparison can be saved')
    path = Path(output_dir) / f'{arm}.pt'
    payload = dict(schema='matched_reception', arm=arm, matched_query_state='committed',
                   seed=SEED, fit_episodes=list(FIT), updates=updates,
                   calibrated_head_source=str(CALIBRATED_HEAD),
                   receiver=cpu_state(pilot.receiver), history_readout=cpu_state(pilot.history_readout),
                   head=cpu_state(pilot.first_arrival_head), entry_adapter=cpu_state(pilot.host.entry_adapter))
    with path.open('xb') as output:
        torch.save(payload, output)
    return path


def load_matched(device, arm, *, output_dir=OUT):
    """Return one frozen FactualPilot for its same-named deployment arm."""
    if arm not in MATCHED_HISTORY_ARMS:
        raise ValueError('Choose matched_early or matched_late')
    payload = torch.load(Path(output_dir) / f'{arm}.pt', weights_only=True, map_location='cpu')
    expected = dict(schema='matched_reception', arm=arm, matched_query_state='committed',
                    seed=SEED, fit_episodes=list(FIT), updates=len(FIT))
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError('Checkpoint differs from the frozen matched reception protocol')
    pilot = make_pilot(device, matched_readout=True, matched_query_state='committed', load_receiver=False,
                       load_adapter=False)
    pilot.receiver.load_state_dict(payload['receiver'])
    pilot.history_readout.load_state_dict(payload['history_readout'])
    pilot.first_arrival_head.load_state_dict(payload['head'])
    pilot.host.entry_adapter.load_state_dict(payload['entry_adapter'])
    pilot.matched_reception_arm = arm
    pilot.matched_reception_metadata = {key: payload[key] for key in (*expected, 'calibrated_head_source')}
    return pilot.eval().requires_grad_(False)


def protocol():
    return dict(schema='matched_reception', fit=list(FIT), development=list(DEV), unseen=list(HOLDOUT),
                arms=list(MATCHED_HISTORY_ARMS), seed=SEED, matched_query_state='committed',
                calibrated_head_source=str(CALIBRATED_HEAD), receiver_initialization='fresh',
                history_readout_initialization='zero', optimizer='Adam', learning_rate=LEARNING_RATE,
                gradient_clip_norm=CLIP_NORM, updates_per_arm=len(FIT), goal_weights={'original': .5, 'paired': .5},
                roots=list(range(70)), comparison='history', chronological_credit='complete, no detach',
                fixed_modules=['native_host', 'entry_adapter', 'first_arrival_head'])


def run(*, device='cuda', output_dir=OUT):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'protocol.json').write_text(json.dumps(protocol(), indent=2), encoding='utf-8')
    torch.set_num_threads(1)
    np.random.seed(SEED)
    started = time.perf_counter()
    result = dict(status='running', stage='initialization', device=str(device), source_data=str(DATA),
                  completed_updates={arm: 0 for arm in MATCHED_HISTORY_ARMS})
    try:
        pilot = make_training_pilot(device)
        initial = dict(receiver=cpu_state(pilot.receiver), history_readout=cpu_state(pilot.history_readout),
                       head=cpu_state(pilot.first_arrival_head), entry_adapter=cpu_state(pilot.host.entry_adapter))
        with (output_dir / 'initialization.pt').open('xb') as output:
            torch.save(initial, output)
        with h5py.File(DATA, 'r') as data, sdpa_kernel(SDPBackend.MATH):
            validate_panel(data, FIT)
            result['stage'] = 'fitting'
            for arm in MATCHED_HISTORY_ARMS:
                pilot.receiver.load_state_dict(initial['receiver'])
                pilot.history_readout.load_state_dict(initial['history_readout'])
                optimizer = torch.optim.Adam(trainable_parameters(pilot), lr=LEARNING_RATE)
                for episode_id in FIT:
                    result.update(active_arm=arm, active_episode=episode_id)
                    partner = partner_episode_id(episode_id)
                    if partner not in FIT:
                        raise ValueError('A fitting goal partner must belong to FIT')
                    cases = goal_cases(pilot, data[f'episodes/{episode_id}'], data[f'episodes/{partner}'])
                    row = train_episode(pilot, arm, cases, optimizer)
                    append(output_dir / 'training.jsonl', dict(arm=arm, episode=episode_id, partner=partner, **row))
                    result['completed_updates'][arm] += 1
                    print(json.dumps(dict(arm=arm, episode=episode_id, nll=row['nll'])), flush=True)
                for name, module in (('head', pilot.first_arrival_head), ('entry_adapter', pilot.host.entry_adapter)):
                    if any(not torch.equal(value, initial[name][key]) for key, value in cpu_state(module).items()):
                        raise AssertionError(f'The fixed {name} changed')
                save_matched(pilot, arm, output_dir=output_dir, updates=result['completed_updates'][arm])
        result['status'] = 'completed_two_independent_fits'
    except BaseException as error:
        result.update(status='stopped_without_retry', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        result['seconds'] = time.perf_counter() - started
        result['process_memory'] = psutil.Process().memory_info()._asdict()
        result['process_memory_scope'] = ('OS peak_wset included' if 'peak_wset' in result['process_memory']
                                          else 'Only final observed RSS; no process peak counter available')
        if str(device).startswith('cuda') and torch.cuda.is_initialized():
            result['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved()
        (output_dir / 'run.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def self_test():
    import unittest
    tests = unittest.defaultTestLoader.loadTestsFromName('test_learn_matched_reception')
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true')
    action.add_argument('--self-test', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.run:
        run(device=args.device, output_dir=args.output_dir)
    else:
        print(json.dumps(protocol(), indent=2))
