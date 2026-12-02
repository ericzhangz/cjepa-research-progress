"""Repair a completed activity's postcondition metadata without any simulation."""
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent


def main():
    archive=HERE/'accounting_attempt000'
    archive.mkdir(exist_ok=False)
    for name in ('result.json','task0_full_result.json','resources.jsonl','protocol.json','PROTOCOL.md'):
        shutil.copy2(HERE/name,archive/name)
    task=json.loads((HERE/'task0_full_result.json').read_text())
    result=json.loads((HERE/'result.json').read_text())
    assert result['resource_stop_reason'] is None
    assert result['model_state_exactly_unchanged'] and result['all_model_parameter_gradients_none']
    assert task['activity_raw_steps']==350 and task['receipts']==70 and task['replans']==37
    assert task['error']=='AssertionError: '
    assert "assert task['replans']==35" in task['traceback']
    steps=[json.loads(s) for s in (HERE/'task0_full_steps.jsonl').read_text().splitlines()]
    replans=[json.loads(s) for s in (HERE/'task0_full_replans.jsonl').read_text().splitlines()]
    receipts=[json.loads(s) for s in (HERE/'task0_full_receipts.jsonl').read_text().splitlines()]
    assert [s['raw_step'] for s in steps]==list(range(1,351))
    assert [s['raw_step'] for s in receipts]==list(range(5,351,5))
    assert [r['before_raw_step'] for r in replans]==list(range(0,331,10))+[335,340,345]
    assert all(r['original_solve_record']['num_samples']==16 and r['original_solve_record']['n_iters']==[5] for r in replans)
    hits=[s['raw_step'] for s in steps if s['terminated'][0]]
    assert not hits, 'Only no-success wall-clock reconstruction is supported; never invent success timing'
    task.update(status='completed',postcondition_accounting_assertion_repaired=True,
        original_assertion_record='accounting_attempt000/task0_full_result.json',
        official_metrics_reconstructed_from_completed_step_journal=True,
        official_metrics=dict(success_rate=0.,episode_successes=[False],seeds=[42],
            wall_clock_to_success=[None],steps_to_success=[None],
            loaded_eval_original_lengths=[task['original_frames']],steps_to_success_success_only=None),
        work=receipts[-1]['work'],solve_records=[r['original_solve_record'] for r in replans])
    result['runs']=[task]
    result['status']='completed_first_activity_continuation_pending'
    repair=dict(error='post-run query count expected35 but native actual37',completed_activity_not_repeated=True,
        resource_retry=False,source_rule_unchanged=True,completed_task=0,completed_arm='full',
        actual_controls=350,actual_receipts=70,actual_queries=37,unattempted_runs=result['unattempted_runs'])
    for name,value in (('task0_full_result.json',task),('result.json',result),('accounting_repair.json',repair)):
        (HERE/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(repair))


if __name__=='__main__': main()
