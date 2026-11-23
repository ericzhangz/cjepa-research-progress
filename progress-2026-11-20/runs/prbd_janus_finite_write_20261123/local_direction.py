"""Post-solve localization: derivative at zero along the saved update; no fitted scale."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from native_write import issue

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"research/p1a"))
from prbd_dino_arrival_native_probe import DEFAULT_CHECKPOINT, NativeArrival, OUT


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",type=Path,default=DEFAULT_CHECKPOINT)
    ap.add_argument("--archive",type=Path,default=OUT)
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(args.archive/"author_source"))
    p=torch.load(args.checkpoint,map_location="cpu")
    host=p["predictor"].eval().cuda().requires_grad_(False)
    for att,_ in host.transformer.layers:
        att.bias=att.bias.cuda()
    enc=p["action_encoder"].eval().cuda().requires_grad_(False)
    del p
    op=NativeArrival(SimpleNamespace(predictor=host,num_hist=3))
    data=torch.load(args.archive/"native_tensors.pt",map_location="cpu")
    states=torch.load(HERE/"states.pt",map_location="cpu")["state"]
    rows=[]
    for i in range(len(states)):
        w=data["source_z"][i:i+1].cuda(); u=states[i:i+1].cuda()
        obs=data["observed"][i:i+1].cuda()
        y=obs[:,0,3]; north_raw=w.new_tensor([0,-.2]).expand(1,5,2)
        north=enc(((north_raw-w.new_tensor([-.0087,.0068]))/w.new_tensor([.2019,.2002])).reshape(1,1,10))[:,0]
        hold=w[:,0,0,-10:]; east=w[:,-1,0,-10:]
        public=op.append(w,y,east)
        def read(x):
            f=op.canonical_obs(issue(op,w,x))
            return f,op.values(op.append(w,f,east))
        def contrast(x,h):
            out=[]
            for cmd in (north,hold):
                win=public.clone()
                win[:,-1,:,-10:]=cmd[:,None]
                for _ in range(h):
                    pred=issue(op,win,x)
                    win=op.append(win,pred[...,:394],cmd)
                out.append(op.canonical_obs(pred))
            return out[0]-out[1]
        zero=torch.zeros_like(u)
        def dot(x,y):
            return (x.double()*y.double()).sum().item()
        def measure(base,target,jv):
            res=target-base
            return {"residual_ss":dot(res,res),"response_ss":dot(jv,jv),"direction_dot":dot(res,jv)}
        (f0,g0),(jf,jg)=torch.autograd.functional.jvp(read,zero,u)
        row={"root":i,"public_source":measure(f0,y,jf),"recoded_source":measure(g0,op.values(public),jg),"future":[]}
        for h in range(1,5):
            d,jd=torch.autograd.functional.jvp(lambda x:contrast(x,h),zero,u)
            row["future"].append(measure(d,obs[:,0,3+h]-obs[:,1,3+h],jd))
        rows.append(row)
    def aggregate(vals):
        return {"positive_roots":sum(v["direction_dot"]>0 for v in vals),
                "cosine":sum(v["direction_dot"] for v in vals)/
                (sum(v["residual_ss"] for v in vals)*sum(v["response_ss"] for v in vals))**.5}
    summary={k:aggregate([r[k] for r in rows]) for k in ("public_source","recoded_source")}
    summary["future"]=[aggregate([r["future"][h] for r in rows]) for h in range(4)]
    (HERE/"local_direction.json").write_text(json.dumps({"roots":rows,"summary":summary},indent=2)+"\n")
    print(summary)

if __name__=="__main__":
    main()
