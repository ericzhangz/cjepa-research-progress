"""Check split overlap numerically and MSE arithmetic without reusing the model."""
import json
from pathlib import Path
import numpy as np
import torch
here=Path(__file__).resolve().parent
from run import DATA,IDS
d=json.loads((here/'scores.json').read_text())
panels=[]
for s,ids in IDS.items():
    a=torch.load(DATA/s/'rel_actions.pth',map_location='cpu',weights_only=True)[list(ids),:50].double()
    panels.extend((s,ep,x) for ep,x in zip(ids,a))
duplicates=[]; mu=[]
for i,(s,e,a) in enumerate(panels):
    for t,f,b in panels[i+1:]:
        delta=float((a-b).abs().max())
        if delta==0:duplicates.append([s,e,t,f])
        if s!=t:mu.append(delta)
res=[]
for arm in ('frozen','one_reader_step'):
    for ep in d[arm].values():
        for r in ep['scores'].values():
            expected=(384*np.array(r['visual_MSE'])+10*np.array(r['proprio_MSE']))/394.
            res.append(float(np.max(np.abs(expected-r['MSE']))))
assert not duplicates and max(res)<1e-10
v={'split_distinct_executed_actions':{'checked_train_ids':IDS['train'],'checked_val_ids':IDS['val'],'all_50_raw_actions_equal_pairs':duplicates,'min_cross_split_max_component_gap_in_stored_action_units':min(mu)},'max_mse_recomposition_error':max(res),'MSE_records_checked':len(res),'arithmetic_verification_scope':'does not establish heldout from other projects or eliminate perceptually similar scenes'}
(here/'verification.json').write_text(json.dumps(v,indent=2))
print(v)
