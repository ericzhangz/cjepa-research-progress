"""Recompute fixed-panel summaries from saved measurements; no model call."""
from collections import defaultdict
import json
from pathlib import Path
import statistics as stats

HERE=Path(__file__).resolve().parent


def mean(rows,key):
    return stats.mean(row[key] for row in rows)


def grouped_effect(rows,key='risk_gain'):
    episodes=defaultdict(list)
    for row in rows:
        episodes[row['episode']].append(row[key])
    values={str(ep):stats.mean(items) for ep,items in episodes.items()}
    return dict(mean=stats.mean(values.values()),positive_episodes=sum(v>0 for v in values.values()),
                episodes=len(values),views=len(rows),per_episode=values)


def main():
    initial=json.loads((HERE/'native_response_initial.json').read_text(encoding='utf8'))
    final=json.loads((HERE/'native_response_evaluation.json').read_text(encoding='utf8'))
    mediation=json.loads((HERE/'native_response_consumption.json').read_text(encoding='utf8'))
    trace=[json.loads(line) for line in (HERE/'native_response_training.jsonl').read_text().splitlines()]
    result={'initial':initial['summary'],'final':final['summary'],'continuation':{},'effects':{},'mediation':{},
            'training_joint_updates':len(trace),'optimizer_steps':2*len(trace),
            'training_elapsed_seconds':trace[-1]['elapsed_seconds'],
            'peak_training_allocated_bytes':max(row['cuda_peak_allocated_bytes'] for row in trace),
            'sequential_gradient':final['sequential_gradient']}
    for role,source in [('initial',initial),('final',final)]:
        for h,condition in [(1,'empty'),(4,'empty'),(4,'actual_lag2')]:
            rows=[r for r in source['continuations'] if r['horizon']==h and r['condition']==condition]
            result['continuation'][f'{role}_H{h}_{condition}']={key:mean(rows,key) for key in ['shift_squared','source_risk','destination_risk']}
            result['continuation'][f'{role}_H{h}_{condition}'].update(
                source_bias=stats.mean(r['source']-r['truth'] for r in rows),
                destination_bias=stats.mean(r['destination']-r['truth'] for r in rows))
    for h in (1,4):
        for root in (None,4,6):
            suffix='all' if root is None else f'root{root}'
            for arm in ('zero_all','erase_old_before_current','skip_current','skip_first_write'):
                rows=[r for r in final['differences'] if r['horizon']==h and r['control']==arm and (root is None or r['root']==root)]
                result['effects'][f'H{h}_{suffix}_{arm}']=grouped_effect(rows)
            rows=[r for r in mediation['rows'] if r['horizon']==h and (root is None or r['root']==root)]
            result['mediation'][f'H{h}_{suffix}']=dict(**grouped_effect(rows),
                current_frame_rms=mean(rows,'current_frame_rms'),
                future_visual_change_rms=mean(rows,'future_visual_change_rms'),
                mean_abs_response_difference=stats.mean(abs(r['delta']) for r in rows))
    (HERE/'native_response_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
