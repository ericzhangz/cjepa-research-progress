"""Fixed original-task Ant learning panel, read only through bounded ranges."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import traceback

import h5py
import numpy as np
import psutil

import fetch_original_goals as shared

HERE=Path(__file__).resolve().parent
DATA=HERE/'goal_activity_learning.h5'
PROTOCOL=dict(schema='official_original_goal_activity_learning_panel',
    locked_before_panel_payload_read=True,source_filename=shared.SOURCE,
    source_url=shared.PROTOCOL['source_url'],source_size_bytes=shared.PROTOCOL['source_size_bytes'],
    source_episode_ids=list(range(1559,1575)),fit_episode_ids=list(range(1559,1571)),
    development_episode_ids=list(range(1571,1575)),
    trajectory_type=shared.PROTOCOL['trajectory_type'],
    selection='Consecutive16 after the first4 wiring examples; fixed irrespective of outcomes.',
    previous_four_used_for_training=False,raw_rows_inclusive=[0,350],actual_controls=350,
    native_stride=5,native_frames=71,complete_native_blocks=70,
    goal='Original public RGB recorded at reset, no goal proprio invented.',
    success='Original post-control success raw1..350; raw0 retained separately; cumulative OR is factual-policy outcome.',
    network_payload_limit_bytes=120_000_000,range_cache='Shared only with the identical official probing_train source.',
    new_network_ledger='goal_activity_learning_network.json',single_process=True,
    model_loaded=False,simulator_used=False,training_run=False,selection_uses_outcomes=False)


def save(name,value): shared.save(name,value)


def reader_for_panel(ledger_name=None):
    reader=shared.make_reader()
    reader.limit=PROTOCOL['network_payload_limit_bytes']
    reader.ledger_path=HERE/(ledger_name or PROTOCOL['new_network_ledger'])
    reader.ledger=json.loads(reader.ledger_path.read_text()) if reader.ledger_path.exists() else dict(
        payload_bytes=0,requests=0,limit_bytes=reader.limit,ranges=[],
        note='Panel HTTP payload only; exact existing probing_train cache reused; no whole-file request.')
    return reader


def acquire_episode(source,episode_id,output,*,split=None):
    n=351
    length=int(source['ep_len'][episode_id])
    offset=int(source['ep_offset'][episode_id])
    if length!=402: raise ValueError('Fixed source episode is not a complete402-row collection')
    raw=slice(offset,offset+n)
    native=np.arange(0,n,5)
    rows=offset+native
    raw_step=source['step_idx'][raw]
    raw_episode=source['ep_idx'][raw]
    np.testing.assert_array_equal(raw_step,np.arange(n))
    np.testing.assert_array_equal(raw_episode,np.full(n,episode_id))
    goal_xy=source['goal_xy'][raw]
    goal_ij=source['goal_ij'][raw]
    for value in (goal_xy,goal_ij): np.testing.assert_array_equal(value,np.broadcast_to(value[0],value.shape))
    # Check the full original goal, including the source tail beyond the panel;
    # this validates task identity only and supplies no future policy inputs.
    goal=source['goal'][offset:offset+length]
    if not np.all(goal==goal[0]): raise ValueError('Original RGB goal changes over source402 rows')
    qpos=source['qpos'][rows]
    qvel=source['qvel'][rows]
    source_proprio=source['proprio'][rows]
    np.testing.assert_allclose(source_proprio,np.concatenate((qpos,qvel),axis=-1),atol=1e-6,rtol=0)
    proprio=np.concatenate((qpos[:,2:],qvel),axis=-1).astype(np.float32)
    pixels=source['pixels'][offset:offset+n:5]
    controls=source['action'][offset:offset+350]
    if not np.isfinite(controls).all() or np.max(np.abs(controls))>1:
        raise ValueError('Invalid bounded original350 executed controls')
    raw_success=source['success'][raw]
    raw_xy=source['xy'][raw]
    distance=np.linalg.norm(raw_xy-goal_xy,axis=-1)
    np.testing.assert_array_equal(raw_success[1:]>0,distance[1:]<=1.0)
    if split is None:
        split='fit' if episode_id in PROTOCOL['fit_episode_ids'] else 'development'
    group=output.create_group(f'episodes/{episode_id}')
    group.attrs.update(complete=False,source_episode_id=episode_id,source_offset=offset,
        original_episode_length=length,declared_raw_budget=350,split=split,
        original_goal_known_at_reset=True,goal_proprio_available=False,
        goal_rgb_constant_full_source402=True,trajectory_type=PROTOCOL['trajectory_type'])
    values=dict(goal_rgb=goal[0],pixels=pixels,proprio=proprio,actions=controls.reshape(70,5,8),
        raw_success=raw_success,raw_actions=controls,raw_indices=native,source_rows=rows,
        raw_row_indices=np.arange(n),raw_source_step_idx=raw_step,raw_source_ep_idx=raw_episode,
        raw_source_id=source['id'][raw],raw_xy=raw_xy,goal_xy=goal_xy[0],goal_ij=goal_ij[0],
        qpos=qpos,qvel=qvel,source_proprio=source_proprio,
        raw_reward=source['reward'][raw],raw_terminated=source['terminated'][raw],
        raw_truncated=source['truncated'][raw])
    for key,value in values.items(): group.create_dataset(key,data=value,compression='gzip',compression_opts=1)
    hits=np.flatnonzero(raw_success[1:]>0)+1
    entry=dict(episode_id=episode_id,split=split,source_offset=offset,source_length=length,
        original_goal_rgb_constant_full402=True,goal_proprio_available=False,
        trajectory_type=PROTOCOL['trajectory_type'],first_success_control=None if not len(hits) else int(hits[0]),
        initial_success_excluded_from_outcome=bool(raw_success[0]>0),cumulative_success_by350=bool(len(hits)),
        raw_observations=351,actual_controls=350,native_frames=71,native_blocks=70,
        fields={key:dict(shape=list(v.shape),dtype=str(v.dtype)) for key,v in values.items()})
    group.attrs.update(complete=True,record_json=json.dumps(entry))
    output.flush()
    return entry


def verify_local(report):
    result=dict(status='verified',episodes=[],goal_proprio_invented=False,torch_imported='torch' in sys.modules,
        raw0_separate=True,source_type_directly_recorded=False)
    with h5py.File(DATA,'r') as data:
        assert bool(data.attrs['complete'])
        assert sorted(map(int,data['episodes']))==PROTOCOL['source_episode_ids']
        for episode_id in PROTOCOL['source_episode_ids']:
            e=data[f'episodes/{episode_id}']
            assert bool(e.attrs['complete'])
            assert e['pixels'].shape==(71,64,64,3) and e['pixels'].dtype==np.uint8
            assert e['proprio'].shape==(71,27) and e['actions'].shape==(70,5,8)
            assert e['raw_success'].shape==(351,) and e['goal_rgb'].shape==(64,64,3)
            assert not any(key.startswith('goal_proprio') for key in e)
            np.testing.assert_array_equal(e['raw_indices'][:],np.arange(0,351,5))
            np.testing.assert_array_equal(e['source_rows'][:],e.attrs['source_offset']+e['raw_indices'][:])
            np.testing.assert_array_equal(e['raw_source_step_idx'][:],np.arange(351))
            np.testing.assert_array_equal(e['raw_source_ep_idx'][:],np.full(351,episode_id))
            np.testing.assert_array_equal(e['actions'][:].reshape(350,8),e['raw_actions'][:])
            np.testing.assert_array_equal(e['proprio'][:],np.concatenate((e['qpos'][:,2:],e['qvel'][:]),-1).astype(np.float32))
            np.testing.assert_array_equal(e['raw_xy'][:][::5],e['qpos'][:,:2])
            expected=np.linalg.norm(e['raw_xy'][1:]-e['goal_xy'][:],axis=-1)<=1
            np.testing.assert_array_equal(e['raw_success'][1:]>0,expected)
            assert (e.attrs['split']=='fit')==(episode_id in PROTOCOL['fit_episode_ids'])
            result['episodes'].append(dict(episode_id=episode_id,split=str(e.attrs['split']),
                original_goal_constant=bool(e.attrs['goal_rgb_constant_full_source402']),
                first_success_control=json.loads(e.attrs['record_json'])['first_success_control'],
                cumulative_success_by350=bool(expected.any())))
    for split in ('fit','development'):
        selected=[e for e in result['episodes'] if e['split']==split]
        result[split]=dict(episodes=len(selected),positive=sum(e['cumulative_success_by350'] for e in selected),
            negative=sum(not e['cumulative_success_by350'] for e in selected),censored=0)
    save('goal_activity_learning_verification.json',result)
    return result


def main():
    if DATA.exists(): raise FileExistsError('Fixed panel output exists; preserve it without replacement')
    save('goal_activity_learning_protocol.json',PROTOCOL)
    reader=reader_for_panel()
    started=time.monotonic()
    report=dict(status='started',protocol=PROTOCOL,episodes=[])
    try:
        with h5py.File(reader,'r',driver='fileobj',rdcc_nbytes=1024**2) as source,h5py.File(DATA,'x') as output:
            output.attrs.update(schema=PROTOCOL['schema'],protocol_json=json.dumps(PROTOCOL),complete=False)
            for episode_id in PROTOCOL['source_episode_ids']:
                entry=acquire_episode(source,episode_id,output)
                report['episodes'].append(entry)
                save('goal_activity_learning_report.json',report)
                print(json.dumps(dict(phase='episode_ready',episode=episode_id,split=entry['split'],
                    first_success_control=entry['first_success_control'],payload_bytes=reader.ledger['payload_bytes'])),flush=True)
            output.attrs['complete']=True
        verification=verify_local(report)
        report.update(status='fixed16_original_goal_learning_panel_verified',artifact=str(DATA),
            artifact_bytes=DATA.stat().st_size,verification=verification)
    except BaseException as error:
        report.update(status='stopped_without_selection_change',error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
        raise
    finally:
        reader.close()
        report.update(network_payload_bytes=reader.ledger['payload_bytes'],network_requests=reader.ledger['requests'],
            elapsed_seconds=time.monotonic()-started,process_memory=psutil.Process().memory_info()._asdict(),
            torch_imported='torch' in sys.modules)
        save('goal_activity_learning_report.json',report)
    print(json.dumps(dict(status=report['status'],payload_bytes=report['network_payload_bytes'],
        fit=verification['fit'],development=verification['development'])),flush=True)
    return 0


def materialize_matched_holdout(destination, source_file=None):
    """Stage only the declared episodes. Publish only a complete, new archive."""
    from matched_reception_data import HOLDOUT, validate_panel

    destination=Path(destination)
    if destination.exists(): raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as tempdir:
        staged=Path(tempdir)/destination.name
        with ExitStack() as resources:
            if source_file is None:
                reader=reader_for_panel('matched_reception_holdout_network.json')
                resources.callback(reader.close)
                source=resources.enter_context(h5py.File(reader,'r',driver='fileobj',rdcc_nbytes=1024**2))
            else:
                source=resources.enter_context(h5py.File(source_file,'r',rdcc_nbytes=1024**2))
            with h5py.File(staged,'x') as output:
                output.attrs.update(complete=False,schema='matched_reception_holdout',
                    source_filename=shared.SOURCE,source_episode_ids=HOLDOUT)
                for episode_id in HOLDOUT:
                    acquire_episode(source,episode_id,output,split='holdout')
                output.attrs['complete']=True
                validate_panel(output,HOLDOUT)
        os.link(staged,destination)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matched-holdout',action='store_true',
                        help='stage reserved episodes 1575–1590 in a separate archive')
    parser.add_argument('--source-file',type=Path,help='local official HDF5 for the matched holdout')
    args=parser.parse_args()
    if args.matched_holdout:
        from matched_reception_data import HOLDOUT_DATA
        materialize_matched_holdout(HOLDOUT_DATA,args.source_file)
    elif args.source_file is not None:
        parser.error('--source-file requires --matched-holdout')
    else:
        raise SystemExit(main())
