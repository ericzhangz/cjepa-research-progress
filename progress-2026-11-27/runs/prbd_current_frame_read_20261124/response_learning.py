"""One frozen-protocol, full-native ordinary PushT response-learning pilot.

The former PCA experiment is response_learning_archived_pca.py. This entry
extends the existing actual visual receipt and author rollout; no synthetic
future, mode label, endpoint-coordinate probe, or test-set fit is used.
"""
import argparse
from dataclasses import replace
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

import public_pusht_host as public
from public_pusht_visual_arrival import PublicVisualArrival, forecast_from_committed
from conditional_response import NativeConditionalResponse, prepend_actual_event
from amortized_reception import AmortizedReceiver
from native_response_data import load_cases

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'native_response_protocol.json'
ARMS = ('full', 'zero_all', 'erase_old_before_current', 'skip_current', 'skip_first_write')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def scalar(value):
    result = float(value.detach()) if torch.is_tensor(value) else float(value)
    if not np.isfinite(result):
        raise FloatingPointError('Nonfinite scalar; fixed protocol requires abort')
    return result


def labels(frame):
    if frame.ndim == 3:
        frame = frame[:, None]
    return dict(visual=frame[..., :384], proprio=frame[:, :, 0, 384:])


def actual_cost(frame, goal, alpha):
    target, reference = labels(frame), labels(goal)
    return ((target['visual'] - reference['visual']).square().mean((-2, -1))
            + alpha * (target['proprio'] - reference['proprio']).square().mean(-1))


def terminal(pred):
    return replace(pred, mean={k: v[:, -1:] for k, v in pred.mean.items()},
                   moments={k: v[:, -1:] for k, v in pred.moments.items()})


def replay(receiver, case, goal, root, arm='full'):
    """Only causal real arrivals; tests/targets are absent from this function."""
    if arm not in ARMS or root not in (4, 6):
        raise ValueError((arm, root))
    state = case.facts[:, :3]
    receipts = []
    for j in range(3, root + 1):
        if arm == 'erase_old_before_current' and j == root:
            state = case.facts[:, j-3:j]
        before = state
        command = case.commands[:, j-1:j]
        skip = (arm == 'zero_all' or arm == 'skip_current' and j == root
                or arm == 'skip_first_write' and j == 3)
        if skip:
            gain = state.new_zeros(1, 6, 1, 64)
            state = torch.cat((before, case.facts[:, j:j+1]), 1)[:, -3:]
        else:
            prepared = receiver.prepare(before, case.commands[:, j-3:j-1], goal,
                                        command, 15 - (j - 1), False)
            state, gain, _ = receiver.receive(prepared, case.visual_caches[j],
                                              case.facts[:, j], command)
        receipts.append(dict(index=j, old=before, new=state, gain=gain))
    return state, receipts


def response_calls(case, state, receipts, root, horizon):
    """Source H+1 and destination H end at exactly the same real observation."""
    future = case.commands[:, root:root+horizon]
    conditions_list = [()]
    if horizon == 4:
        conditions_list.append(((2, case.facts[:, root+2]),))
    for conditions in conditions_list:
        role = 'empty' if not conditions else 'actual_lag2'
        source_actions, source_conditions = prepend_actual_event(
            case.commands[:, root-1:root], case.facts[:, root], future, conditions)
        yield role, 'source', receipts[-1]['old'], case.commands[:, root-3:root-1], source_actions, source_conditions
        yield role, 'destination', state, case.commands[:, root-2:root], future, conditions


def forward(response, call):
    _, _, frames, history, future, conditions = call
    return response(frames, history, future, conditions=conditions)


def grad_norm(parameters):
    squares = [p.grad.detach().square().sum() for p in parameters if p.grad is not None]
    return scalar(torch.stack(squares).sum().sqrt()) if squares else 0.0


def set_grad(parameters, enabled):
    for parameter in parameters:
        parameter.requires_grad_(enabled)


def checks(response, receiver, case, goal, alpha):
    with torch.no_grad():
        state, receipts = replay(receiver, case, goal, 6)
        fullfact = case.facts[:, 4:7]
        anchor = scalar((state - fullfact).abs().max())
        snapshot = state.clone()
        native, native_tokens = forecast_from_committed(
            response.host, state, case.commands[:, 4:6], case.commands[:, 6:10])
        empty = response(state, case.commands[:, 4:6], case.commands[:, 6:10])
        token_parity = torch.equal(empty.tokens, native_tokens)
        if anchor > 3e-5 or not token_parity or not torch.equal(snapshot, state):
            raise AssertionError(('zero/native/isolation', anchor, token_parity))
        calls = list(response_calls(case, state, receipts, 6, 4))
        for _, side, _, history, future, cond in calls:
            if history.shape[1] != 2 or future.shape[1] != (5 if side == 'source' else 4):
                raise AssertionError('source/destination actual action alignment')
            if any(not 0 < lag < future.shape[1] for lag, _ in cond):
                raise AssertionError('Condition cannot be its own endpoint')
    theta = [p for p in response.parameters() if p.requires_grad]
    set_grad(theta, False)
    state, receipts = replay(receiver, case, goal, 6)
    pred = response(state, case.commands[:, 4:6], case.commands[:, 6:10])
    risk = (pred.expected_goal_cost(labels(goal), alpha)['total'][:, -1]
            - actual_cost(case.facts[:, 10], goal, alpha)[:, 0]).square().mean()
    gradient = torch.autograd.grad(risk, receiver.W_u.weight)[0]
    norm = scalar(gradient.norm())
    if norm <= 0:
        raise AssertionError('Real endpoint loss has no native write gradient')
    set_grad(theta, True)
    return dict(zero_write_max_abs=anchor, empty_native_tokens_equal=token_parity,
                public_state_not_mutated=True, endpoint_action_alignment=True,
                receiver_future_arguments=False, initial_write_gradient_norm=norm,
                frame_shape=list(state.shape), factual_input_shape=list(case.facts[:, 6].shape))


def save_checkpoint(response, receiver, step, optimizer_theta=None, optimizer_psi=None):
    state = dict(step=step, predictor=response.host.predictor.state_dict(),
                 response_extra={k: v for k, v in response.state_dict().items() if not k.startswith('host.')},
                 receiver=receiver.state_dict())
    if optimizer_theta is not None:
        state.update(optimizer_theta=optimizer_theta.state_dict(), optimizer_psi=optimizer_psi.state_dict())
    torch.save(state, HERE / ('native_response_initial_checkpoint.pt' if step == 0 else 'native_response_checkpoint.pt'))


def fit(response, receiver, cases, goals, protocol):
    learning = protocol['learning']
    theta = [p for p in response.parameters() if p.requires_grad]
    psi = list(receiver.parameters())
    theta_opt = torch.optim.Adam(theta, lr=learning['theta_learning_rate'])
    psi_opt = torch.optim.Adam(psi, lr=learning['psi_learning_rate'])
    schedule = list(itertools.product(range(2), range(8), range(2), (1, 4)))
    if len(schedule) != learning['joint_updates']:
        raise AssertionError('Frozen schedule changed')
    trace = HERE / 'native_response_training.jsonl'
    if trace.exists():
        raise FileExistsError('Do not rerun or overwrite the fixed training trace')
    alpha = learning['alpha']
    started = time.monotonic()
    with trace.open('x', encoding='utf8') as stream:
        for step, (cycle, index, goal_index, horizon) in enumerate(schedule, 1):
            case, goal = cases[index].case_to('cuda'), goals[goal_index].cuda()
            target = labels(case.facts[:, 6+horizon])
            truth = actual_cost(case.facts[:, 6+horizon], goal, alpha)[:, 0]
            theta_opt.zero_grad(set_to_none=True)
            psi_opt.zero_grad(set_to_none=True)
            set_grad(theta, True)
            with torch.no_grad():
                state, receipts = replay(receiver, case, goal, 6)
            calls = list(response_calls(case, state, receipts, 6, horizon))
            physical = []
            for call in calls:
                pred = forward(response, call)
                terms = response.calibration_loss(terminal(pred), target)
                physical.append({name: scalar(value) for name, value in terms.items()})
                (terms['total'] / len(calls)).backward()
                del pred, terms
            theta_gradient = grad_norm(theta)
            torch.nn.utils.clip_grad_norm_(theta, learning['gradient_clip_L2'], error_if_nonfinite=True)
            theta_opt.step()
            theta_opt.zero_grad(set_to_none=True)
            set_grad(theta, False)
            state, receipts = replay(receiver, case, goal, 6)
            calls = list(response_calls(case, state, receipts, 6, horizon))
            task = []
            for call_index, call in enumerate(calls):
                pred = forward(response, call)
                score = pred.expected_goal_cost(labels(goal), alpha)['total'][:, -1]
                loss = (score - truth).square().mean()
                task.append(dict(condition=call[0], side=call[1], prediction=scalar(score[0]),
                                 truth=scalar(truth[0]), risk=scalar(loss)))
                (loss / len(calls)).backward(retain_graph=call_index < len(calls)-1)
                del pred, score, loss
            psi_gradient = grad_norm(psi)
            torch.nn.utils.clip_grad_norm_(psi, learning['gradient_clip_L2'], error_if_nonfinite=True)
            psi_opt.step()
            set_grad(theta, True)
            row = dict(step=step, cycle=cycle, episode=case.episode, goal=goal_index, horizon=horizon,
                       physical=physical, task=task, theta_gradient_norm=theta_gradient,
                       psi_gradient_norm=psi_gradient,
                       receipt_gain_norms=[scalar(r['gain'].norm()) for r in receipts],
                       elapsed_seconds=time.monotonic()-started,
                       cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
            print('update', step, 'episode', case.episode, 'H', horizon,
                  'physical', np.mean([p['total'] for p in physical]),
                  'task', np.mean([p['risk'] for p in task]),
                  'elapsed', round(row['elapsed_seconds'], 1), flush=True)
            del state, receipts, calls, case, goal, target, truth
    save_checkpoint(response, receiver, len(schedule), theta_opt, psi_opt)


def evaluate(response, receiver, cases, goals, alpha, *, initialization=False):
    rows, continuations, tensors = [], [], []
    arms = ('full',) if initialization else ARMS
    with torch.no_grad():
        for cpu_case in cases:
            case = cpu_case.case_to('cuda')
            for goal_index, cpu_goal in enumerate(goals):
                goal = cpu_goal.cuda()
                for root in (4, 6):
                    for arm in arms:
                        state, receipts = replay(receiver, case, goal, root, arm)
                        pred = response(state, case.commands[:, root-2:root], case.commands[:, root:root+4])
                        score = pred.expected_goal_cost(labels(goal), alpha)['total']
                        mean, actual = pred.mean, case.public_labels(slice(root+1, root+5))
                        truth = actual_cost(case.facts[:, root+1:root+5], goal, alpha)
                        point = ((mean['visual'] - labels(goal)['visual']).square().mean((-2,-1))
                                 + alpha * (mean['proprio'] - labels(goal)['proprio']).square().mean(-1))
                        for h in range(4):
                            saved_score, saved_truth = scalar(score[0,h]), scalar(truth[0,h])
                            saved_point = scalar(point[0,h])
                            rows.append(dict(episode=case.episode, goal=goal_index, root=root, arm=arm,
                                             horizon=h+1, prediction=saved_score, truth=saved_truth,
                                             risk=(saved_score-saved_truth)**2,
                                             original_point_cost=saved_point,
                                             original_point_risk=(saved_point-saved_truth)**2,
                                             visual_mse=scalar((mean['visual'][:,h]-actual['visual'][:,h]).square().mean()),
                                             proprio_mse=scalar((mean['proprio'][:,h]-actual['proprio'][:,h]).square().mean()),
                                             visual_moment_mse=scalar((pred.moments['visual'][:,h]-actual['visual'][:,h].square().mean(-1)).square().mean()),
                                             proprio_moment_mse=scalar((pred.moments['proprio'][:,h]-actual['proprio'][:,h].square().mean(-1)).square().mean()),
                                             gain_norm=scalar(receipts[-1]['gain'].norm())))
                        tensors.append(dict(episode=case.episode, goal=goal_index, root=root, arm=arm,
                                            arrived_public=state[:,-1].cpu(), gain=receipts[-1]['gain'].cpu(),
                                            future_visual=pred.mean['visual'].cpu(), future_proprio=pred.mean['proprio'].cpu()))
                        if arm == 'full':
                            for horizon in (1,4):
                                paired = {}
                                calibration = {}
                                for call in response_calls(case,state,receipts,root,horizon):
                                    conditional = forward(response,call)
                                    value = scalar(conditional.expected_goal_cost(labels(goal),alpha)['total'][0,-1])
                                    target = scalar(actual_cost(case.facts[:,root+horizon],goal,alpha)[0,0])
                                    paired.setdefault(call[0],{})[call[1]] = value
                                    calibration.setdefault(call[0],{})[call[1]] = {
                                        key:scalar(val) for key,val in response.calibration_loss(
                                            terminal(conditional),labels(case.facts[:,root+horizon])).items()}
                                for condition, values in paired.items():
                                    continuations.append(dict(episode=case.episode,goal=goal_index,root=root,
                                                              horizon=horizon,condition=condition,truth=target,
                                                              **values,shift_squared=(values['destination']-values['source'])**2,
                                                              calibration=calibration[condition],
                                                              source_risk=(values['source']-target)**2,
                                                              destination_risk=(values['destination']-target)**2))
                        del pred, state, receipts
            print('evaluated', 'initial' if initialization else 'final', case.episode, flush=True)
    differences = []
    if not initialization:
        by_key = {(r['episode'],r['goal'],r['root'],r['horizon'],r['arm']):r for r in rows}
        for row in rows:
            if row['arm'] != 'full':
                continue
            key = (row['episode'],row['goal'],row['root'],row['horizon'])
            for arm in ARMS[1:]:
                control = by_key[key+(arm,)]
                delta = row['prediction'] - control['prediction']
                gain = control['risk'] - row['risk']
                identity = 2*delta*(row['truth']-control['prediction']) - delta**2
                if abs(gain-identity)>1e-7:
                    raise AssertionError('Directed actual-risk identity')
                differences.append(dict(episode=row['episode'],goal=row['goal'],root=row['root'],
                                        horizon=row['horizon'],control=arm,delta=delta,risk_gain=gain,
                                        directed_term=2*delta*(row['truth']-control['prediction']),
                                        magnitude_cost=delta**2))
    summary = {}
    for arm in arms:
        summary[arm] = {str(h):{field:float(np.mean([r[field] for r in rows if r['arm']==arm and r['horizon']==h]))
                              for field in ('risk','visual_mse','proprio_mse','visual_moment_mse','proprio_moment_mse','original_point_risk')}
                        for h in (1,4)}
    result = dict(status='initialization' if initialization else 'final_fixed_update64',summary=summary,
                  rows=rows,continuations=continuations,differences=differences)
    return result,tensors


def sequential_gradient_check(response,receiver,case,goal,alpha):
    theta = [p for p in response.parameters() if p.requires_grad]
    set_grad(theta,False)
    state,receipts = replay(receiver,case,goal,6)
    pred = response(state,case.commands[:,4:6],case.commands[:,6:10])
    score = pred.expected_goal_cost(labels(goal),alpha)['total'][0,-1]
    loss = (score-actual_cost(case.facts[:,10],goal,alpha)[0,0]).square()
    grads = torch.autograd.grad(loss,[r['gain'] for r in receipts],allow_unused=True)
    result = dict(episode=case.episode,root=6,horizon=4,condition='empty',
                  risk=scalar(loss),gradient_norms={str(r['index']):None if g is None else scalar(g.norm())
                                                  for r,g in zip(receipts,grads)},
                  first_receipt_frame_outside_current_window=True)
    set_grad(theta,True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('check','run','evaluate','evaluate-initial'))
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding='utf8'))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(protocol['learning']['seed'])
    np.random.seed(protocol['learning']['seed'])
    with public.offline_author_imports():
        model,bound,host_metadata=public.load_public_host()
        op=PublicVisualArrival(model)
        response=NativeConditionalResponse(model,checkpoint_blocks=True).cuda().eval()
        receiver=AmortizedReceiver(model,op).cuda().eval()
        fit_cases,eval_cases,goals,data_metadata=load_cases(model,op,bound,protocol)
        alpha=protocol['learning']['alpha']
        if args.mode in ('check','run'):
            check=checks(response,receiver,fit_cases[0].case_to('cuda'),goals[0].cuda(),alpha)
            write_json(HERE/'native_response_checks.json',dict(**check,host=host_metadata,data=data_metadata,
                       theta_parameters=sum(p.numel() for p in response.parameters() if p.requires_grad),
                       psi_parameters=sum(p.numel() for p in receiver.parameters()),
                       train_eval_mode='eval; dropout disabled, parameter gradients enabled as specified'))
            print('checks passed',check,flush=True)
        if args.mode=='check':
            return
        if args.mode=='run':
            if (HERE/'native_response_training.jsonl').exists():
                raise FileExistsError('Fixed pilot already started; do not repeat fitting')
            save_checkpoint(response,receiver,0)
            initial,_=evaluate(response,receiver,eval_cases,goals,alpha,initialization=True)
            write_json(HERE/'native_response_initial.json',initial)
            fit(response,receiver,fit_cases,goals,protocol)
        else:
            initial_mode=args.mode=='evaluate-initial'
            checkpoint=torch.load(HERE/('native_response_initial_checkpoint.pt' if initial_mode else 'native_response_checkpoint.pt'),map_location='cuda')
            if checkpoint['step']!=(0 if initial_mode else protocol['learning']['joint_updates']):
                raise ValueError('Evaluation requires the locked final checkpoint')
            model.predictor.load_state_dict(checkpoint['predictor'])
            response.load_state_dict(checkpoint['response_extra'],strict=False)
            receiver.load_state_dict(checkpoint['receiver'])
            del checkpoint
            if initial_mode:
                initial,_=evaluate(response,receiver,eval_cases,goals,alpha,initialization=True)
                write_json(HERE/'native_response_initial.json',initial)
                return
        result,tensors=evaluate(response,receiver,eval_cases,goals,alpha)
        result['sequential_gradient']=sequential_gradient_check(response,receiver,eval_cases[0].case_to('cuda'),goals[0].cuda(),alpha)
        write_json(HERE/'native_response_evaluation.json',result)
        torch.save(tensors,HERE/'native_response_tensors.pt')
        print(json.dumps(result['summary'],indent=2),flush=True)


if __name__=='__main__':
    main()
