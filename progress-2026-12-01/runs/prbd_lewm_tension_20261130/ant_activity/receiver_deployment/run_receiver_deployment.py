"""One locked CUDA deployment: official Ant tasks0/1 x trained full/no_prep."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
import traceback

HERE=Path(__file__).resolve().parent
ACTIVITY=HERE.parent
RUN=ACTIVITY.parent
CODE=RUN/'benchmark_runtime/H-JEPA'
ASSETS=RUN/'benchmark_assets/hjepa'
sys.path[:0]=[str(ACTIVITY),str(CODE/'h_jepa'),str(CODE)]
os.environ['HJEPA_HOME']=str(ASSETS)
os.environ['MUJOCO_GL']='glfw'
os.environ['MPLBACKEND']='Agg'

import numpy as np
import psutil
import torch
from sklearn.preprocessing import StandardScaler
from torch.nn.attention import SDPBackend,sdpa_kernel
from omegaconf import OmegaConf

from ant_host import AntHost
from learn_factual import FactualPilot
from planning_consumer import AntPlanningConsumer,AntPlanningWorldStepper,make_world_model_policy
from receiver_deployment.public_archive import (PublicEpisodeArchive, finish_public_archive,
                                               SCHEMA as PUBLIC_ARCHIVE_SCHEMA)
import planning_eval as original
import stable_worldmodel as swm
from stable_worldmodel.world import _find_env_method
from stable_worldmodel.policy import PlanConfig
from stable_worldmodel.solver import GradientSolver
from stable_worldmodel.solver.solver import get_planning_horizon

PROTOCOL=json.loads((HERE/'protocol.json').read_text())
LIMIT=PROTOCOL['cuda_reserved_cap_bytes']
RESERVE=PROTOCOL['system_available_ram_reserve_bytes']


def serial(value):
    if torch.is_tensor(value): return serial(value.detach().cpu().numpy())
    if isinstance(value,np.ndarray): return serial(value.tolist())
    if isinstance(value,np.generic): return serial(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    if isinstance(value,dict): return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [serial(v) for v in value]
    return value


def save(path,value):
    path.write_text(json.dumps(serial(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')


class Monitor:
    def __init__(self,resumed=False,*,output_dir=None):
        self.process=psutil.Process()
        self.started=time.perf_counter()
        self.stop=threading.Event()
        self.reason=None
        self.active='setup'
        self.peaks={}
        destination=HERE if output_dir is None else Path(output_dir)
        self.stream=(destination/('resources_continuation.jsonl' if resumed else 'resources.jsonl')).open('x',encoding='utf-8')
        self.thread=threading.Thread(target=self.loop,daemon=True)

    def sample(self,write=False):
        row=dict(run=self.active,seconds=time.perf_counter()-self.started,rss_bytes=self.process.memory_info().rss,
            available_ram_bytes=psutil.virtual_memory().available,cuda_allocated_bytes=torch.cuda.memory_allocated(),
            cuda_reserved_bytes=torch.cuda.memory_reserved())
        p=self.peaks.setdefault(self.active,dict(rss_peak_bytes=0,min_available_ram_bytes=2**63,
                                                sampled_cuda_reserved_peak_bytes=0))
        p['rss_peak_bytes']=max(p['rss_peak_bytes'],row['rss_bytes'])
        p['min_available_ram_bytes']=min(p['min_available_ram_bytes'],row['available_ram_bytes'])
        p['sampled_cuda_reserved_peak_bytes']=max(p['sampled_cuda_reserved_peak_bytes'],row['cuda_reserved_bytes'])
        if row['available_ram_bytes']<RESERVE: self.reason='system available RAM below512MiB reserve'
        if row['cuda_reserved_bytes']>LIMIT: self.reason='CUDA reserved memory exceeded6GiB cap'
        if write:
            self.stream.write(json.dumps(row)+'\n')
            self.stream.flush()
        return row

    def loop(self):
        count=0
        while not self.stop.wait(.1):
            self.sample(write=count%10==0)
            count+=1

    def check(self):
        row=self.sample()
        if self.reason: raise MemoryError(self.reason)
        return row

    def close(self):
        self.stop.set()
        self.thread.join()
        self.sample(write=True)
        self.stream.close()


def run_one(task_id,arm,pilot,payload,cfg,process,monitor,pair_initial,pair_first_plan,*,
            output_dir=None,score_mode='native_goal_cost',task_head=None):
    destination=HERE if output_dir is None else Path(output_dir)
    if score_mode not in ('native_goal_cost','first_arrival'):
        raise ValueError('This deployment supports native_goal_cost or first_arrival')
    if score_mode=='first_arrival' and task_head is None:
        raise ValueError('First-arrival deployment requires its explicit trained task head')
    name=f'task{task_id}_{arm}'
    monitor.active=name
    monitor.check()
    torch.cuda.reset_peak_memory_stats()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    consumer=AntPlanningConsumer(pilot,arm=arm,score_mode=score_mode)
    solver=GradientSolver(consumer,n_steps=5,num_samples=16,batch_size=1,device='cuda',seed=42,
        optimizer_cls=torch.optim.AdamW,optimizer_kwargs={'lr':.3})
    config=PlanConfig(**OmegaConf.to_container(cfg.plan_config,resolve=True))
    policy=make_world_model_policy(consumer,solver,config,process=process,
        transform={'pixels':pilot.host.image_transform,'goal':pilot.host.image_transform})
    bridge=AntPlanningWorldStepper(consumer)
    task=dict(task_id=task_id,arm=arm,status='running',activity_raw_steps=0,replans=0,receipts=0,
        setup_settle_calls=[],underlying_ogbench_step_calls=0,setup_physical_steps=0,
        scorer_calls=0,task_head_calls=0,score_mode=score_mode,model_weight_updates=0,phase='setup')
    world=None
    public_archive=None
    started=time.perf_counter()
    files={key:(destination/f'{name}_{key}.jsonl').open('x',encoding='utf-8')
           for key in ('steps','replans','receipts','cost_calls')}

    def log(key,value):
        files[key].write(json.dumps(serial(value),allow_nan=False)+'\n')
        files[key].flush()

    if score_mode=='native_goal_cost':
        scorer_hook=pilot.scorer.register_forward_hook(lambda *args: task.__setitem__('scorer_calls',task['scorer_calls']+1))
    else:
        scorer_hook=task_head.register_forward_hook(lambda *args: task.__setitem__('task_head_calls',task['task_head_calls']+1))
    try:
        world=swm.World(**OmegaConf.to_container(cfg.world,resolve=True),image_shape=(64,64),verbose=0)
        native_reset=world.reset
        def reset(seed=None,options=None):
            return native_reset(seed=[int(s) for s in seed] if seed is not None else None,options=options)
        world.reset=reset
        env=world.envs.unwrapped.envs[0]
        env.action_space.seed(42)
        settle=_find_env_method(env,'settled_info_from_xy')
        if settle is None: raise RuntimeError('Published settled_info_from_xy entry absent')
        owner=settle.__self__
        physical_step=owner.env.step
        def counted_step(*args,**kwargs):
            output=physical_step(*args,**kwargs)
            task['underlying_ogbench_step_calls']+=1
            return output
        owner.env.step=counted_step
        def counted_settle(*args,**kwargs):
            before=task['underlying_ogbench_step_calls']
            output=settle(*args,**kwargs)
            task['setup_settle_calls'].append(dict(xy=np.asarray(args[0]).tolist(),
                primitive_control_calls=task['underlying_ogbench_step_calls']-before))
            return output
        owner.settled_info_from_xy=counted_settle
        world.set_policy(policy)
        native_reset_activity=consumer.reset_activity
        def reset_activity(rgb,proprio,goal_rgb,goal_raw_proprio=None):
            nonlocal public_archive
            if public_archive is not None:
                raise RuntimeError('One public archive covers exactly one actual activity reset')
            public_inputs=[np.asarray(value).copy() for value in (rgb,proprio,goal_rgb)]
            result=native_reset_activity(rgb,proprio,goal_rgb,goal_raw_proprio)
            path=destination/f'{name}_public.h5'
            public_archive=PublicEpisodeArchive(path,run_name=name,task_id=task_id,arm=arm,
                score_mode=score_mode,pixels=public_inputs[0],proprio=public_inputs[1],goal_rgb=public_inputs[2])
            task.update(public_archive=str(path),public_archive_schema=PUBLIC_ARCHIVE_SCHEMA)
            return result
        consumer.reset_activity=reset_activity
        native_observe=consumer.observe_executed_block
        def observe(actions,rgb,proprio,*,raw_step):
            before=consumer.public_version
            public_inputs=[np.asarray(value).copy() for value in (rgb,proprio,actions)]
            z=native_observe(actions,rgb,proprio,raw_step=raw_step)
            if public_archive is None:
                raise RuntimeError('A real receipt requires its archived actual reset')
            public_archive.append(raw_step=raw_step,pixels=public_inputs[0],
                proprio=public_inputs[1],actions=public_inputs[2])
            log('receipts',dict(raw_step=raw_step,version_before=before,version_after=consumer.public_version,
                acknowledged_actual_actions=actions,state_norm=consumer.activity_state.value.norm(),
                formed_minus_base_rms=(z-consumer.current_source.base).square().mean().sqrt(),
                work=consumer.work_and_storage()))
            task['receipts']+=1
            return z
        consumer.observe_executed_block=observe
        native_cost=consumer.get_cost
        def cost(info,actions):
            monitor.check()
            version=consumer.public_version
            before=consumer.activity_state.value.clone()
            result=native_cost(info,actions)
            assert consumer.public_version==version
            torch.testing.assert_close(before,consumer.activity_state.value,atol=0,rtol=0)
            log('cost_calls',dict(raw_step=consumer.raw_step,public_version=version,
                candidates_shape=list(actions.shape),action_gradient=actions.requires_grad,costs=result))
            monitor.check()
            return result
        consumer.get_cost=cost
        native_solve=solver.solve
        def solve(info,**kwargs):
            monitor.check()
            expected_keys={'pixels','proprio','goal'} if score_mode=='first_arrival' else {'pixels','proprio','goal','goal_proprio'}
            assert set(info)==expected_keys
            assert consumer.snapshot.raw_step==bridge.completed_steps==policy._steps_taken
            assert consumer.snapshot.public_version==consumer.public_version
            before=consumer.activity_state.value.clone()
            tick=time.perf_counter()
            outputs=native_solve(info,**kwargs)
            torch.cuda.synchronize()
            torch.testing.assert_close(before,consumer.activity_state.value,atol=0,rtol=0)
            selected=outputs['actions']
            if task['replans']==0:
                if arm=='full': pair_first_plan[task_id]=selected.numpy().copy()
                else: np.testing.assert_array_equal(pair_first_plan[task_id],selected.numpy())
                task['paired_first_plan_exact']=True
            keep=min(config.receding_horizon,selected.shape[1])
            commands=process['action'].inverse_transform(selected[:,:keep].reshape(-1,8).numpy().copy()).reshape(1,keep*5,8)
            row=dict(replan=task['replans'],before_raw_step=consumer.raw_step,public_version=consumer.public_version,
                policy_input_keys=sorted(info),selected_normalized_actions=selected,
                selected_raw_execution_actions=commands,original_solve_record=solver.solve_records[-1],
                seconds=time.perf_counter()-tick,resources=monitor.check(),query_commits=0)
            log('replans',row)
            task['replans']+=1
            print(json.dumps(serial(dict(phase='replan_complete',run=name,replan=row['replan'],raw=consumer.raw_step,
                horizon=row['original_solve_record']['horizon'],seconds=row['seconds'],resources=row['resources']))),flush=True)
            return outputs
        solver.solve=solve
        original_get_action=policy.get_action
        latest={}
        def get_action(*args,**kwargs):
            value=original_get_action(*args,**kwargs)
            latest['action']=value.copy()
            return value
        policy.get_action=get_action
        initialized=False
        def step():
            nonlocal initialized
            monitor.check()
            if not initialized:
                import mujoco
                from replay_candidate import integration_state
                physics=owner.env.unwrapped
                initial={key:np.asarray(world.infos[key]).copy() for key in
                    ('pixels','proprio','xy','qpos','qvel','goal','goal_proprio','goal_xy','goal_qpos','goal_qvel')}
                initial['integration_state']=integration_state(physics)
                if arm=='full': pair_initial[task_id]=initial
                else:
                    assert set(initial)==set(pair_initial[task_id])
                    for key,value in initial.items(): np.testing.assert_array_equal(value,pair_initial[task_id][key])
                np.savez_compressed(destination/f'{name}_initial.npz',**initial)
                task['paired_initial_and_goal_exact']=True
                task['setup_physical_steps']=task['underlying_ogbench_step_calls']
                assert [x['primitive_control_calls'] for x in task['setup_settle_calls']]==[5,5]
                bridge.reset_from_info(world.infos)
                initialized=True
                task['phase']='activity'
            bridge.step(world)
            task['activity_raw_steps']=bridge.completed_steps
            log('steps',dict(raw_step=bridge.completed_steps,executed_action=latest['action'],
                terminated=world.terminateds,truncated=world.truncateds,info_success=world.infos.get('success'),
                xy=world.infos.get('xy'),public_raw_step=consumer.raw_step,public_version=consumer.public_version,
                pending_controls=len(bridge.pending),policy_steps_taken=policy._steps_taken,
                queue_remaining=len(policy._action_buffer),cumulative_success=bridge.cumulative_success))
            monitor.check()
        world.step=step
        episode=dict(payload['data'][task_id])
        episode['seed']=torch.full((len(episode['pixels']),),42,dtype=torch.int64)
        subset={**payload,'data':[episode],'columns':[*payload['columns'],'seed'],
                'episodes_idx':[int(payload['episodes_idx'][task_id])]}
        task.update(original_episode_idx=subset['episodes_idx'][0],original_frames=len(episode['pixels']),
                    expert_interior_or_actions_in_policy=False)
        with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
            metrics=world.evaluate_from_dataset(None,episodes_idx=None,start_steps=None,
                goal_offset_steps=cfg.eval.goal_offset_steps,eval_budget=350,
                callables=OmegaConf.to_container(cfg.eval.callables,resolve=True),load_eval_trajs_path=subset,
                process=process,start_state_mode=cfg.eval.start_state_mode,goal_state_mode=cfg.eval.goal_state_mode)
        task['official_metrics']=metrics  # Persist evaluator output even if a later audit assertion fails.
        assert bridge.completed_steps==350 and consumer.public_version==70 and task['receipts']==70
        expected=[]
        clock=0
        while clock<350:
            horizon=get_planning_horizon(configured_horizon=23,replanning_interval=10,steps_taken=clock,eval_budget=350)
            expected.append(horizon)
            clock+=min(2,horizon)*5
        assert task['replans']==len(expected) and [r['horizon'] for r in solver.solve_records]==expected and not bridge.pending
        assert all(r['num_samples']==16 and r['n_iters']==[5] for r in solver.solve_records)
        if score_mode=='native_goal_cost': assert not task['scorer_calls']
        else: assert task['task_head_calls']>0
        assert task['underlying_ogbench_step_calls']-task['setup_physical_steps']==350
        assert bool(metrics['episode_successes'][0])==bool(bridge.cumulative_success[0])
        task.update(status='completed',official_metrics=metrics,work=consumer.work_and_storage(),
                    solve_records=solver.solve_records)
    except BaseException as error:
        task.update(status='stopped_without_retry',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        raise
    finally:
        try:
            if public_archive is not None:
                finish_error=finish_public_archive(public_archive,executed_raw_steps=bridge.completed_steps,
                    run_status=task['status'],original_error=sys.exc_info()[1])
                if finish_error is not None:
                    task['public_archive_finish_error']=finish_error
        finally:
            scorer_hook.remove()
            if world is not None: world.close()
            for stream in files.values(): stream.close()
            torch.cuda.synchronize()
            task.update(seconds=time.perf_counter()-started,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),sampled_resources=monitor.peaks.get(name),
                process_memory=psutil.Process().memory_info()._asdict())
            save(destination/f'{name}_result.json',task)
    return task


def main(resume_completed_postcondition=False):
    if not resume_completed_postcondition and ((HERE/'result.json').exists() or (HERE/'resources.jsonl').exists()):
        raise FileExistsError('Preserve this prelocked deployment; no overwrite or resource retry')
    if resume_completed_postcondition:
        repair=json.loads((HERE/'accounting_repair.json').read_text())
        assert repair['completed_activity_not_repeated'] and repair['resource_retry'] is False
    monitor=Monitor(resume_completed_postcondition)
    monitor.thread.start()
    result=dict(status='running',protocol=PROTOCOL,runs=[],unattempted_runs=PROTOCOL['run_order'].copy(),
        base_checkpoint=str(ACTIVITY/'extension_learning/trained.pt'),
        receiver_checkpoint=str(ACTIVITY/'assignment_learning/receiver.pt'),
        versions={n:importlib.metadata.version(n) for n in ('torch','torchvision','transformers','scikit-learn','gymnasium','mujoco','ogbench')})
    pilot=None
    before={}
    if resume_completed_postcondition:
        previous=json.loads((HERE/'result.json').read_text())
        result.update(runs=previous['runs'],unattempted_runs=previous['unattempted_runs'],
            accounting_repair=repair,first_attempt_seconds=previous['seconds'],
            first_attempt_resource_peaks=previous['resource_peaks'],
            first_attempt_model_state_exactly_unchanged=previous['model_state_exactly_unchanged'])
    try:
        monitor.check()
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(LIMIT/torch.cuda.get_device_properties(0).total_memory,0)
        cfg=original.load_eval_config('ant_flat')
        cfg.cache_dir=str(ASSETS)
        cfg.seed=42
        cfg.solver.num_samples=16
        cfg.solver.n_steps=5
        cfg.world.num_envs=1
        cfg.world.max_episode_steps=700
        cfg.eval.num_eval=1
        cfg.load_eval_trajs_path=str(CODE/'h_jepa/assets/eval_trajs/ant/expert_grid_d3_n50.pt')
        (HERE/'eval_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True),encoding='utf-8')
        payload=torch.load(cfg.load_eval_trajs_path,map_location='cpu',mmap=True,weights_only=False)
        assert len(payload['data'])==50 and 'seed' not in payload['columns']
        host=AntHost('cuda')
        host.enable_entry_adapter()
        pilot=FactualPilot(host).to(host.device).eval()
        fitted=torch.load(result['base_checkpoint'],map_location='cpu',weights_only=True)
        assert set(fitted)=={k for k,p in pilot.named_parameters() if p.requires_grad}
        pilot.load_state_dict(fitted,strict=False)
        pilot.receiver.load_state_dict(torch.load(result['receiver_checkpoint'],map_location=host.device,weights_only=True),strict=True)
        pilot.requires_grad_(False)
        del fitted
        before={k:v.detach().cpu().clone() for k,v in pilot.state_dict().items()}
        process={}
        for key in ('action','proprio'):
            scaler=StandardScaler()
            scaler.mean_=getattr(host,key+'_mean').detach().cpu().numpy()
            scaler.scale_=getattr(host,key+'_std').detach().cpu().numpy()
            process[key]=scaler
            if key=='proprio': process['goal_proprio']=scaler
        monitor.check()
        initial,first_plans={},{}
        if resume_completed_postcondition:
            for task in result['runs']:
                assert task['status']=='completed' and task['activity_raw_steps']==350
                task_id,arm=task['task_id'],task['arm']
                assert arm=='full'
                with np.load(HERE/f'task{task_id}_{arm}_initial.npz') as saved:
                    initial[task_id]={k:saved[k].copy() for k in saved.files}
                first=json.loads((HERE/f'task{task_id}_{arm}_replans.jsonl').read_text().splitlines()[0])
                first_plans[task_id]=np.asarray(first['selected_normalized_actions'],dtype=np.float32)
        for task_id,arm in PROTOCOL['run_order']:
            if any(r['task_id']==task_id and r['arm']==arm for r in result['runs']): continue
            result['unattempted_runs'].remove([task_id,arm])
            save(HERE/'result.json',result)
            task=run_one(task_id,arm,pilot,payload,cfg,process,monitor,initial,first_plans)
            result['runs'].append(task)
            save(HERE/'result.json',result)
            gc.collect()
        result['status']='completed_four_prelocked_deployments'
    except BaseException as error:
        result.update(status='stopped_without_retry',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        print(result['traceback'],flush=True)
        # The interrupted run writes its own result in finally; include it once.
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
        result.update(seconds=time.perf_counter()-monitor.started,resource_peaks=monitor.peaks,
            process_memory=psutil.Process().memory_info()._asdict(),resource_stop_reason=monitor.reason)
        save(HERE/'result.json',result)
    print(json.dumps(serial(dict(status=result['status'],runs=[{k:r.get(k) for k in
        ('task_id','arm','status','activity_raw_steps','official_metrics','seconds')} for r in result['runs']],
        unattempted_runs=result['unattempted_runs']))),flush=True)
    return 0 if result['status']=='completed_four_prelocked_deployments' else 2


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-completed-postcondition',action='store_true')
    args=parser.parse_args()
    raise SystemExit(main(args.resume_completed_postcondition))
