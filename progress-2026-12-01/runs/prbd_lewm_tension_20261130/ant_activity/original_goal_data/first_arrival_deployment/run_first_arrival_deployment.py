"""Reuse the verified real Ant executor for the prelocked first-arrival pilot.

Default invocation checks preparation using only the standard library. --run
starts CUDA deployment; the coordinating agent must first release training.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ACTIVITY=HERE.parent.parent
RUN=ACTIVITY.parent
COMMON=ACTIVITY/'receiver_deployment/run_receiver_deployment.py'
PROTOCOL=json.loads((HERE/'protocol.json').read_text())


def check_preparation():
    assert PROTOCOL['official_task_ids']==[2,3]
    assert PROTOCOL['run_order']==[[2,'full'],[2,'no_prep'],[3,'full'],[3,'no_prep']]
    assert PROTOCOL['consumer_score_mode']=='first_arrival' and PROTOCOL['expected_replans']==37
    assert PROTOCOL['expected_real_receipts']==70 and PROTOCOL['raw_activity_budget']==350
    tree=ast.parse(COMMON.read_text(encoding='utf-8'))
    execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_one')
    defaults={arg.arg:ast.literal_eval(value) for arg,value in zip(execute.args.kwonlyargs,execute.args.kw_defaults)}
    assert defaults==dict(output_dir=None,score_mode='native_goal_cost',task_head=None)
    ast.parse(Path(__file__).read_text(encoding='utf-8'))
    loader=ACTIVITY/'learn_first_arrival.py'
    loader_ready=False
    if loader.exists():
        module=ast.parse(loader.read_text(encoding='utf-8'))
        loader_ready=any(isinstance(n,ast.FunctionDef) and n.name=='load_deployed' for n in module.body)
    checkpoint=RUN/PROTOCOL['checkpoint']
    result=dict(status='cpu_preparation_checked_no_deployment',shared_executor=str(COMMON),
        shared_default_preserved=defaults,loader_exists=loader.exists(),loader_function_exists=loader_ready,
        checkpoint_exists=checkpoint.exists(),torch_imported='torch' in sys.modules,
        model_loaded=False,environment_created=False,gpu_started=False,
        execution_gate=PROTOCOL['execution_gate'])
    (HERE/'preparation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def run():
    if (HERE/'result.json').exists() or (HERE/'resources.jsonl').exists():
        raise FileExistsError('Preserve the fixed first-arrival deployment without overwrite or retry')
    if not (RUN/PROTOCOL['checkpoint']).exists():
        raise FileNotFoundError('The predeclared trained checkpoint has not been published')
    sys.path[:0]=[str(ACTIVITY),str(COMMON.parent)]
    import gc
    import importlib.metadata
    import traceback
    import run_receiver_deployment as common
    from learn_first_arrival import load_deployed

    torch,np,OmegaConf=common.torch,common.np,common.OmegaConf
    assert common.LIMIT==PROTOCOL['cuda_reserved_cap_bytes']
    assert common.RESERVE==PROTOCOL['system_available_ram_reserve_bytes']
    monitor=common.Monitor(output_dir=HERE)
    monitor.thread.start()
    pilot=None
    before={}
    result=dict(status='running',protocol=PROTOCOL,runs=[],unattempted_runs=PROTOCOL['run_order'].copy(),
        checkpoint=str(RUN/PROTOCOL['checkpoint']),
        versions={n:importlib.metadata.version(n) for n in
            ('torch','torchvision','transformers','scikit-learn','gymnasium','mujoco','ogbench')})
    try:
        monitor.check()
        torch.set_num_threads(PROTOCOL['torch_cpu_threads'])
        torch.cuda.set_per_process_memory_fraction(common.LIMIT/torch.cuda.get_device_properties(0).total_memory,0)
        cfg=common.original.load_eval_config('ant_flat')
        cfg.cache_dir=str(common.ASSETS)
        cfg.seed=42
        cfg.solver.num_samples=16
        cfg.solver.n_steps=5
        cfg.world.num_envs=1
        cfg.world.max_episode_steps=700
        cfg.eval.num_eval=1
        cfg.load_eval_trajs_path=str(common.CODE/'h_jepa/assets/eval_trajs/ant/expert_grid_d3_n50.pt')
        assert (cfg.plan_config.horizon,cfg.plan_config.receding_horizon,cfg.plan_config.action_block)==(23,2,5)
        assert (cfg.eval.start_state_mode,cfg.eval.goal_state_mode)==('xy_neutral','xy_neutral')
        (HERE/'eval_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True),encoding='utf-8')
        payload=torch.load(cfg.load_eval_trajs_path,map_location='cpu',mmap=True,weights_only=False)
        assert len(payload['data'])==50 and 'seed' not in payload['columns']
        pilot=load_deployed('cuda')
        pilot.eval().requires_grad_(False)
        if not all(hasattr(pilot,key) for key in ('host','receiver','first_arrival_head')):
            raise TypeError('load_deployed must return the existing pilot with host, receiver and first_arrival_head')
        host=pilot.host
        if pilot.receiver.goal_width!=256:
            raise ValueError('The deployed receiver must accept the actual256D RGB goal')
        if any(p.device!=host.device for module in (pilot.receiver,pilot.first_arrival_head) for p in module.parameters()):
            raise ValueError('The deployed receiver and first-arrival head must share the native host device')
        result['loader_contract']=dict(receiver_goal_width=pilot.receiver.goal_width,
            host_device=str(host.device),receiver_and_head_on_host_device=True)
        before={k:v.detach().cpu().clone() for k,v in pilot.state_dict().items()}
        process={}
        for key in ('action','proprio'):
            scaler=common.StandardScaler()
            scaler.mean_=getattr(host,key+'_mean').detach().cpu().numpy()
            scaler.scale_=getattr(host,key+'_std').detach().cpu().numpy()
            process[key]=scaler
            if key=='proprio': process['goal_proprio']=scaler
        monitor.check()
        initial,first_plans={},{}
        for task_id,arm in PROTOCOL['run_order']:
            result['unattempted_runs'].remove([task_id,arm])
            common.save(HERE/'result.json',result)
            task=common.run_one(task_id,arm,pilot,payload,cfg,process,monitor,initial,first_plans,
                output_dir=HERE,score_mode='first_arrival',task_head=pilot.first_arrival_head)
            assert task['replans']==37 and task['receipts']==70 and task['task_head_calls']>0
            result['runs'].append(task)
            common.save(HERE/'result.json',result)
            gc.collect()
        result['status']='completed_four_prelocked_first_arrival_deployments'
    except BaseException as error:
        result.update(status='stopped_without_retry',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        print(result['traceback'],flush=True)
        known={(r['task_id'],r['arm']) for r in result['runs']}
        for path in sorted(HERE.glob('task*_result.json')):
            value=json.loads(path.read_text())
            if (value['task_id'],value['arm']) not in known: result['runs'].append(value)
    finally:
        if pilot is not None and before:
            changed=[k for k,v in pilot.state_dict().items() if not torch.equal(v.detach().cpu(),before[k])]
            result.update(changed_parameter_or_buffer_tensors=changed,model_state_exactly_unchanged=not changed,
                all_parameters_frozen=all(not p.requires_grad for p in pilot.parameters()),
                all_model_parameter_gradients_none=all(p.grad is None for p in pilot.parameters()))
        monitor.close()
        result.update(seconds=common.time.perf_counter()-monitor.started,resource_peaks=monitor.peaks,
            process_memory=common.psutil.Process().memory_info()._asdict(),resource_stop_reason=monitor.reason)
        common.save(HERE/'result.json',result)
    print(json.dumps(common.serial(dict(status=result['status'],runs=[{k:r.get(k) for k in
        ('task_id','arm','status','activity_raw_steps','official_metrics','seconds')} for r in result['runs']],
        unattempted_runs=result['unattempted_runs']))),flush=True)
    return 0 if result['status']=='completed_four_prelocked_first_arrival_deployments' else 2


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',help='Run only after training and intermediate checks are released')
    args=parser.parse_args()
    if args.run: raise SystemExit(run())
    print(json.dumps(check_preparation(),indent=2))
