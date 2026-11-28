"""Read-only current-reception mediation audit at the fixed final weights.

The primary erase-old control also changes forecast history. Here both
forecast windows retain the identical first two FULL committed frames; only
the current formed frame changes. This isolates old preparation's effect on
reception, rather than its direct presence in the downstream history.
"""
import json
import torch

import response_learning as run
from conditional_response import NativeConditionalResponse
from amortized_reception import AmortizedReceiver
from native_response_data import load_cases


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    protocol=json.loads(run.PROTOCOL.read_text(encoding='utf8'))
    alpha=protocol['learning']['alpha']
    with run.public.offline_author_imports():
        model,bound,_=run.public.load_public_host()
        op=run.PublicVisualArrival(model)
        response=NativeConditionalResponse(model).cuda().eval()
        receiver=AmortizedReceiver(model,op).cuda().eval()
        _,cases,goals,_=load_cases(model,op,bound,protocol)
        checkpoint=torch.load(run.HERE/'native_response_checkpoint.pt',map_location='cuda')
        if checkpoint['step']!=64:
            raise ValueError('Only locked final checkpoint')
        model.predictor.load_state_dict(checkpoint['predictor'])
        response.load_state_dict(checkpoint['response_extra'],strict=False)
        receiver.load_state_dict(checkpoint['receiver'])
        del checkpoint
        rows,tensors=[],[]
        with torch.no_grad():
            for cpu_case in cases:
                case=cpu_case.case_to('cuda')
                for gi,cpu_goal in enumerate(goals):
                    goal=cpu_goal.cuda()
                    for root in (4,6):
                        full,receipts=run.replay(receiver,case,goal,root)
                        erased,erased_receipts=run.replay(receiver,case,goal,root,'erase_old_before_current')
                        hybrid=torch.cat((full[:,:-1],erased[:,-1:]),1)
                        if not torch.equal(hybrid[:,:-1],full[:,:-1]):
                            raise AssertionError('Identical predictor old context required')
                        first=run.forward(response,('empty','destination',full,case.commands[:,root-2:root],case.commands[:,root:root+4],()))
                        other=run.forward(response,('empty','destination',hybrid,case.commands[:,root-2:root],case.commands[:,root:root+4],()))
                        fs=first.expected_goal_cost(run.labels(goal),alpha)['total']
                        cs=other.expected_goal_cost(run.labels(goal),alpha)['total']
                        actual=case.public_labels(slice(root+1,root+5))
                        truth=run.actual_cost(case.facts[:,root+1:root+5],goal,alpha)
                        for h in range(4):
                            f,c,y=map(run.scalar,(fs[0,h],cs[0,h],truth[0,h]))
                            d=f-c
                            rows.append(dict(episode=case.episode,goal=gi,root=root,horizon=h+1,
                                full=f,reception_only_erased=c,truth=y,
                                full_risk=(f-y)**2,reception_only_erased_risk=(c-y)**2,
                                risk_gain=(c-y)**2-(f-y)**2,delta=d,
                                directed_term=2*d*(y-c),magnitude_cost=d*d,
                                current_frame_rms=run.scalar((full[:,-1]-hybrid[:,-1]).square().mean().sqrt()),
                                write_difference_norm=run.scalar((receipts[-1]['gain']-erased_receipts[-1]['gain']).norm()),
                                future_visual_change_rms=run.scalar((first.mean['visual'][:,h]-other.mean['visual'][:,h]).square().mean().sqrt()),
                                full_visual_mse=run.scalar((first.mean['visual'][:,h]-actual['visual'][:,h]).square().mean()),
                                erased_visual_mse=run.scalar((other.mean['visual'][:,h]-actual['visual'][:,h]).square().mean()),
                                full_proprio_mse=run.scalar((first.mean['proprio'][:,h]-actual['proprio'][:,h]).square().mean()),
                                erased_proprio_mse=run.scalar((other.mean['proprio'][:,h]-actual['proprio'][:,h]).square().mean())))
                        tensors.append(dict(episode=case.episode,goal=gi,root=root,
                            fact=case.facts[:,root].cpu(),shared_old=full[:,:-1].cpu(),
                            full_current=full[:,-1].cpu(),erased_current=hybrid[:,-1].cpu()))
                print('reception-only audit',case.episode,flush=True)
        run.write_json(run.HERE/'native_response_consumption.json',dict(
            status='read_only_final_weights_no_refit',
            intervention='same current actual fact, same goal and actions, same two old predictor frames; replace only the current formed frame using erased old preparation',
            boundary='Computational mediation contrast, not a physically observed alternative history or proof of optimal preparation timing.',rows=rows))
        torch.save(tensors,run.HERE/'native_response_consumption_tensors.pt')


if __name__=='__main__':
    main()
