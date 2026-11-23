"""Independent implicit VJP and centered differences on one observed continuation."""
import argparse,json,sys,time
from pathlib import Path
from types import SimpleNamespace

import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/"research/p1a"),str(ROOT/"runs/prbd_janus_finite_write_20261123")]
from native_write import issue
from prbd_dino_arrival_native_probe import OUT,DEFAULT_CHECKPOINT,NativeArrival


def cg(mv,rhs):
    x=torch.zeros_like(rhs); r=rhs.clone(); p=r.clone(); rr=r.double().square().sum()
    rr0=rr.clone(); steps=0
    while rr > rr0*1e-10 and steps < 192:
        ap=mv(p)
        denom=(p.double()*ap.double()).sum()
        if not denom>0: raise ArithmeticError("invalid normal matrix product")
        alpha=float(rr/denom);x=x+alpha*p; r=r-alpha*ap
        nxt=r.double().square().sum();p=r+float(nxt/rr)*p;rr=nxt;steps+=1
    error=float((mv(x)-rhs).double().norm()/rhs.double().norm())
    return x,{"iterations":steps,"true_rel_res":error}


def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("--checkpoint",type=Path,default=DEFAULT_CHECKPOINT)
    pa.add_argument("--archive",type=Path,default=OUT)
    pa.add_argument("--input",type=Path,default=ROOT/"runs/prbd_janus_single_track_20261123/first_train_input.pt")
    args=pa.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,str(args.archive/"author_source"))
    payload=torch.load(args.checkpoint,map_location="cpu")
    model=payload["predictor"].eval().cuda().requires_grad_(False)
    del payload
    for att,_ in model.transformer.layers: att.bias=att.bias.cuda()
    op=NativeArrival(SimpleNamespace(predictor=model,num_hist=3))
    param=op.ff.net[0].weight
    base=param.detach().clone()
    obs,act,_=torch.load(args.input,map_location="cpu");obs=obs.cuda();act=act.cuda()
    def window(t):
        return torch.cat((obs[t-2:t+1],act[t-2:t+1,None].expand(-1,196,-1)),-1).unsqueeze(0)
    w=window(2);a=act[2:3];y=obs[3:4]
    target=op.values(op.append(w,y,a)).detach()
    def source(m):
        z=op.canonical_obs(issue(op,w,m))
        return op.values(op.append(w,z,a))
    def loss(u):
        w3=window(3); pred=issue(op,w3,u)
        w4=op.append(w3,pred[...,:394],act[4:5])
        end=op.canonical_obs(issue(op,w4,u))
        return (end-obs[5:6]).double().square().mean()
    zero=w.new_zeros(1,16,1,64)
    def operators():
        x=zero.clone().requires_grad_()
        g=source(x);e=target-g
        dum=torch.zeros_like(g,requires_grad=True)
        jt,=torch.autograd.grad(g,x,dum,retain_graph=True,create_graph=True)
        def jv(v):
            return torch.autograd.grad(jt,dum,v,retain_graph=True)[0].detach()
        def vj(z):
            return torch.autograd.grad(g,x,z,retain_graph=True)[0].detach()
        return vj(e),lambda v: v+vj(jv(v))
    def solve():
        rhs,A=operators();return cg(A,rhs)
    u,source_solver=solve()
    tmp=u.detach().requires_grad_();l=loss(tmp)
    gu,=torch.autograd.grad(l,tmp)
    _,A=operators();v,adjoint_solver=cg(A,gu.detach());del A
    param.requires_grad_(True)
    directgrad,=torch.autograd.grad(loss(u.detach()),param)
    direct=(directgrad.double()*base.double()).sum().item()
    x=zero.clone().requires_grad_(True)
    # Mixed derivatives ∂θ(Jv), ∂θ(Ju) are obtained by differentiating
    # exact JVPs with autograd, not by treating the linearization as constant.
    g,ju=torch.autograd.functional.jvp(source,x,u.detach(),create_graph=True)
    _,jv=torch.autograd.functional.jvp(source,x,v.detach(),create_graph=True)
    proxy=(jv.double()*(target-g-ju).double()).sum()
    derivative,=torch.autograd.grad(proxy,param)
    implicit=(derivative.double()*base.double()).sum().item()
    del g,ju,jv,proxy,x,derivative
    param.requires_grad_(False)
    finite=[]
    for width in (.002,.001):
        losses=[]
        for sign in (-1,1):
            with torch.no_grad():param.copy_(base*(1+sign*width))
            state,info=solve()
            with torch.no_grad():
                losses.append({"sign":sign,"fresh_state_loss":float(loss(state)),
                               "frozen_state_loss":float(loss(u)),"solve":info})
        fresh=(losses[1]["fresh_state_loss"]-losses[0]["fresh_state_loss"])/(2*width)
        fixed=(losses[1]["frozen_state_loss"]-losses[0]["frozen_state_loss"])/(2*width)
        def rel(a,b):return abs(a-b)/max(abs(a),abs(b),1e-12)
        finite.append({"width":width,"observations":losses,"total_fd":fresh,
                       "direct_fd":fixed,"implicit_by_subtraction":fresh-fixed,
                       "total_rel_difference":rel(fresh,direct+implicit),
                       "direct_rel_difference":rel(fixed,direct),
                       "implicit_rel_difference":rel(fresh-fixed,implicit)})
    with torch.no_grad():
        param.copy_(base);assert torch.equal(param,base)
    d={"episode":"official PushT train 000","read":"frame15 -> actual frame25",
       "parameter_direction":"ff.net.0.weight scaled jointly by 1+t",
       "training_updates":0,"forward_dtype":"float32","reductions":"float64",
       "baseline_loss":float(l),"source":source_solver,"adjoint":adjoint_solver,
       "direct":direct,"implicit":implicit,"total":direct+implicit,
       "finite":finite,"GPU_peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20}
    (HERE/"result.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(d)

if __name__=="__main__":main()
