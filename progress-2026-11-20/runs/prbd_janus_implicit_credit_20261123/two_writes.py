"""Check actual joint-arm VJP for two writes, independently via deployed re-solves."""
from pathlib import Path
import argparse,json,sys
from types import SimpleNamespace
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"research/p1a"),str(ROOT/"runs/prbd_janus_finite_write_20261123"),
              str(ROOT/"runs/prbd_janus_joint_step_20261123")]
from native_write import issue,write
from implicit import implicit_credit
from prbd_dino_arrival_native_probe import OUT,DEFAULT_CHECKPOINT,NativeArrival


def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("--checkpoint",type=Path,default=DEFAULT_CHECKPOINT)
    pa.add_argument("--archive",type=Path,default=OUT)
    pa.add_argument("--input",type=Path,default=ROOT/"runs/prbd_janus_single_track_20261123/first_train_input.pt")
    args=pa.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(args.archive/"author_source"))
    payload=torch.load(args.checkpoint,map_location="cpu");model=payload["predictor"].eval().cuda().requires_grad_(False)
    del payload
    for att,_ in model.transformer.layers:att.bias=att.bias.cuda()
    op=NativeArrival(SimpleNamespace(predictor=model,num_hist=3))
    obs,ac,_=torch.load(args.input,map_location="cpu");obs=obs.cuda();ac=ac.cuda()
    theta=op.ff.net[0].weight;base=theta.detach().clone()
    def win(t):
        return torch.cat((obs[t-2:t+1],ac[t-2:t+1,None].expand(-1,196,-1)),-1)[None]
    zero=obs.new_zeros(1,16,1,64)
    def transitions():
        a,sa=write(op,win(2),obs[3:4],zero)
        b,sb=write(op,win(5),obs[6:7],a)
        return a,b,[sa["normal_relative_residual"],sb["normal_relative_residual"]]
    def loss(b):
        y=issue(op,win(6),b)
        y2=issue(op,op.append(win(6),y[...,:394],ac[7:8]),b)
        return (op.canonical_obs(y2)-obs[8:9]).double().square().mean()
    a,b,rs=transitions()
    theta.requires_grad_(True);b0=b.detach().requires_grad_()
    L=loss(b0);d2,dt=torch.autograd.grad(L,(b0,theta))
    d1,wt2,cs2=implicit_credit(op,win(5),obs[6:7],a,b,d2,theta)
    _,wt1,cs1=implicit_credit(op,win(2),obs[3:4],zero,a,d1,theta)
    def component(g):return float((g.double()*base.double()).sum())
    d,w1,w2=list(map(component,(dt,wt1,wt2)))
    theta.requires_grad_(False)
    finite=[]
    for eps in (.002,.001):
        losses=[]
        for sign in (-1,1):
            with torch.no_grad():theta.copy_(base*(1+sign*eps))
            aa,bb,rr=transitions()
            bf,sf=write(op,win(5),obs[6:7],a)
            with torch.no_grad():losses.append({"both":float(loss(bb)),"second_only":float(loss(bf)),
                "neither":float(loss(b)),"both_forward_relative_residuals":rr,
                "second_only_relative_residual":sf["normal_relative_residual"]})
        fd={k:(losses[1][k]-losses[0][k])/(2*eps) for k in ("both","second_only","neither")}
        analytic=d+w1+w2
        finite.append({"width":eps,"calls":losses,"slopes":fd,"w1_with_its_effect_on_w2":fd["both"]-fd["second_only"],
                       "w2_given_fixed_w1":fd["second_only"]-fd["neither"],
                       "total_absolute_discrepancy":abs(analytic-fd["both"]),
                       "total_relative_discrepancy":abs(analytic-fd["both"])/max(abs(analytic),abs(fd["both"]),1e-30)})
    with torch.no_grad():theta.copy_(base); assert torch.equal(theta,base)
    answer={"inputs":"train 000, writes frame15/frame30, actual H2 frame40",
            "baseline_loss":float(L.detach()),"source_relative_residuals":rs,
            "dual_first":cs1,"dual_second":cs2,"direct":d,
            "w1_including_its_effect_on_next_receive":w1,"w2":w2,"total":d+w1+w2,
            "widths":finite}
    (HERE/"two_write_result.json").write_text(json.dumps(answer,indent=2,allow_nan=False)+"\n")
    print(answer)

if __name__=="__main__":main()
