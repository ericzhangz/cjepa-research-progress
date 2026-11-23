"""Replay all 8 roots; future observations are read only after writes."""
import argparse
import json
import sys
import time
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from native_write import issue, write

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"research/p1a"))
from prbd_dino_arrival_native_probe import OUT, NativeArrival, DEFAULT_CHECKPOINT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,default=DEFAULT_CHECKPOINT)
    parser.add_argument("--archive",type=Path,default=OUT)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(args.archive/"author_source"))
    payload=torch.load(args.checkpoint,map_location="cpu")
    pred=payload["predictor"].eval().cuda().requires_grad_(False)
    for att,_ in pred.transformer.layers:
        att.bias=att.bias.cuda()
    act=payload["action_encoder"].eval().cuda().requires_grad_(False)
    op=NativeArrival(SimpleNamespace(predictor=pred,num_hist=3))
    del payload
    data=torch.load(args.archive/"native_tensors.pt",map_location="cpu")
    archive_arms=data["arms"]
    rows=[]; states=[]
    for i in range(8):
        torch.cuda.reset_peak_memory_stats()
        root_time=time.perf_counter()
        w=data["source_z"][i:i+1].cuda()
        y=data["observed"][i:i+1,0,3].cuda()
        chart=w.new_zeros(1,16,1,64)
        u,st=write(op,w,y,chart)
        states.append(u.to("cpu"))
        torch.save({"root_indices":list(range(len(states))),"state":torch.cat(states)},HERE/"states.pt")
        with torch.no_grad():
            issued=op.canonical_obs(issue(op,w,chart))
        null,nd=write(op,w,issued,chart)
        assert not torch.count_nonzero(null) and nd["cg_steps"]==0
        with torch.no_grad():
            # Source phase complete; both arms read the same true refreshed window.
            truth=data["observed"][i,:,4:].double()
            hold=w[:,0,0,-10:]
            east=w[:,-1,0,-10:]
            northraw=w.new_tensor([0,-.2]).expand(1,5,2)
            north=act(((northraw-w.new_tensor([-.0087,.0068]))/
                       w.new_tensor([.2019,.2002])).reshape(1,1,10))[:,0]
            public=op.append(w,y,east)
            def rollout(m):
                programs=[]
                for cmd in (north,hold):
                    win=public.clone(); endpoints=[]
                    win[:,-1,:,-10:]=cmd[:,None]
                    for h in range(4):
                        out=issue(op,win,m)
                        endpoints.append(op.canonical_obs(out)[0].cpu().double())
                        win=op.append(win,out[...,:394],cmd)
                    programs.append(torch.stack(endpoints))
                return torch.stack(programs)
            baseline=rollout(chart)
            actual=rollout(u)
            be=archive_arms["full"]["forecast"][i].double()
            archive_zero=archive_arms["zero"]["forecast"][i].double()
            parity=(baseline-archive_zero).abs().max().item()
            assert parity < 1e-3
            truth_d=truth[0]-truth[1]
            d0=baseline[0]-baseline[1]
            needed=truth_d-d0
            def score(f):
                d=f[0]-f[1]; delta=d-d0
                return {"contrast_sse":(d-truth_d).square().sum((-1,-2)).tolist(),
                        "endpoint_mse_per_action":(f-truth).square().mean((-1,-2)).tolist(),
                        "dot_required_with_update":(needed*delta).sum((-1,-2)).tolist(),
                        "update_ss":delta.square().sum((-1,-2)).tolist()}
            row={"root":i,"write":st,"zero_innovation_state_max_abs":null.abs().max().item(),
                 "zero_parity_max_abs":parity,"omit":score(baseline),
                 "finite":score(actual),"archive_BE":score(be),
                 "peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
                 "elapsed_seconds":time.perf_counter()-root_time}
            rows.append(row)
            print(i,st,flush=True)
    summary={}
    for arm in ("omit","archive_BE","finite"):
        s=np.asarray([r[arm]["contrast_sse"] for r in rows])
        z=np.asarray([r["omit"]["contrast_sse"] for r in rows])
        dot=np.asarray([r[arm]["dot_required_with_update"] for r in rows]).sum(0)
        mov=np.asarray([r[arm]["update_ss"] for r in rows]).sum(0)
        summary[arm]={"contrast_sse":s.sum(0).tolist(),
                      "gain_pct":((1-s.sum(0)/z.sum(0))*100).tolist(),
                      "roots_improved":(s<z).sum(0).tolist(),
                      "cosine":(dot/np.sqrt(z.sum(0)*mov)).tolist() if arm!="omit" else None,
                      "endpoint_mse":np.asarray([r[arm]["endpoint_mse_per_action"] for r in rows]).mean((0,1)).tolist()}
    result={"device":torch.cuda.get_device_name(),"torch":torch.__version__,"weights_updated":0,
            "state_shape":list(torch.cat(states).shape),"roots":rows,"summary":summary}
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(summary)

if __name__=="__main__":
    main()
