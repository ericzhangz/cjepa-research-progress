import json, sys, gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
HERE=Path(__file__).resolve().parent
R=HERE.parent; S=R/'prbd_janus_single_track_20261123'
sys.path.insert(0,str(S))
import run as base
from native_write import issue, write
from implicit import implicit_credit

def dump(x,path):path.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf8')
def fit(op,data):
    theta=op.ff.net[0].weight; theta.requires_grad_(True)
    direct=torch.zeros_like(theta); wc1=direct.clone(); wc2=direct.clone()
    rows=[]; total=0
    for ep,(obs,act,_) in data.items():
        obs=obs.cuda(); act=act.cuda()
        z=obs.new_zeros(1,16,1,64)
        a,s1=base.state(op,obs,act,3,z)
        b,s2=base.state(op,obs,act,6,a)
        ds=[];ws=[]; losses=[]
        for t,m in ((3,a),(6,b)):
            m=m.detach().requires_grad_(True)
            yh=base.rollout(op,obs,act,t,m)
            loss=(yh-obs[t+1:t+5]).square().mean()/(2*len(data))
            d,w=torch.autograd.grad(loss,(theta,m))
            ds.append(d.detach());ws.append(w.detach());total+=loss.item();losses.append(loss.item())
            del yh,loss,m
        wa,c2,du2=implicit_credit(op,base.window(obs,act,5),obs[6:7],a,b,ws[1],theta)
        _,c1,du1=implicit_credit(op,base.window(obs,act,2),obs[3:4],z,a,ws[0]+wa,theta)
        direct+=ds[0]+ds[1];wc1+=c1;wc2+=c2
        rows.append({'episode':ep,'loss':losses,'state_credit_norm_excluding_direct':(wa-ws[1]).norm().item(),
                     'first':s1,'second':s2,'first_dual':du1,'second_dual':du2})
        print('joint credit',ep,flush=True)
    old=torch.load(S/'reader_step.pt',weights_only=True)
    direct_max=(direct.cpu()-old['gradient']).abs().max().item()
    assert direct_max<1e-5,direct_max
    grad=direct+wc1+wc2
    if not grad.isfinite().all():raise ArithmeticError('nonfinite joint gradient')
    old_theta=theta.detach().clone()
    with torch.no_grad():theta.sub_(grad)
    theta.requires_grad_(False)
    torch.save({'ff.net.0.weight_before':old_theta.cpu(),'ff.net.0.weight_after':theta.cpu(),'gradient':grad.cpu(),'direct':direct.cpu(),'first_implicit':wc1.cpu(),'second_implicit':wc2.cpu()},HERE/'reader_step.pt')
    return {'step_count':1,'total_loss_before':total,'direct_norm':direct.norm().item(),'credit_first_norm':wc1.norm().item(),'credit_second_norm':wc2.norm().item(),'credit_sum_norm':(wc1+wc2).norm().item(),'complete_norm':grad.norm().item(),'cosine_direct_complete':torch.nn.functional.cosine_similarity(direct,grad,dim=0).item(),'reader_reference_max_difference':direct_max,'training':rows}

def panel(op,ae):
    dat=torch.load(base.OUT/'native_tensors.pt',map_location='cpu')
    rows=[]
    for i in range(8):
        win=dat['source_z'][i:i+1].cuda();y=dat['observed'][i:i+1,0,3].cuda()
        zero=win.new_zeros(1,16,1,64); m,st=write(op,win,y,zero)
        with torch.no_grad():
            east=win[:,-1,0,-10:]; hold=win[:,0,0,-10:]
            north=ae(((win.new_tensor([0,-.2]).expand(1,5,2)-win.new_tensor([-.0087,.0068]))/win.new_tensor([.2019,.2002])).reshape(1,1,10))[:,0]
            start=op.append(win,y,east);true=dat['observed'][i,:,4:].cuda()
            scores={}
            for l,chart in (('omit',zero),('write',m)):
                outs=[]
                for cmd in (north,hold):
                    w=start.clone();w[:,-1,:,-10:]=cmd[:,None]
                    pred=[]
                    for h in range(4):
                        f=issue(op,w,chart);pred.append(op.canonical_obs(f)[0])
                        w=op.append(w,f[...,:394],cmd)
                    outs.append(torch.stack(pred))
                vals=torch.stack(outs).double(); truth=true.double()
                scores[l]={'contrast_SSE':((vals[0]-vals[1])-(truth[0]-truth[1])).square().sum((-1,-2)).tolist(),'endpoint_MSE':(vals-truth).square().mean((0,2,3)).tolist()}
            rows.append({'root':i,'arms':scores,'normal_residual':st['normal_relative_residual']})
    return rows
def main():
    assert (HERE/'PROTOCOL.md').is_file()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(0)
    ck=torch.load(base.DEFAULT_CHECKPOINT,map_location='cpu',weights_only=False);p=ck['predictor'].eval().cuda().requires_grad_(False)
    for a,_ in p.transformer.layers:a.bias=a.bias.cuda()
    pe,ae=[ck[k].eval().cuda().requires_grad_(False) for k in ('proprio_encoder','action_encoder')];del ck;gc.collect()
    hub=Path(torch.hub.get_dir()); vis=torch.hub.load(str(hub/'facebookresearch_dinov2_main'),'dinov2_vits14',source='local',pretrained=False)
    vis.load_state_dict(torch.load(hub/'checkpoints/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True));vis=vis.eval().cuda().requires_grad_(False)
    op=base.NativeArrival(SimpleNamespace(predictor=p,num_hist=3))
    sets={s:base.encode(s,vis,pe,ae) for s in base.IDS};del vis,pe;torch.cuda.empty_cache()
    train=fit(op,sets['train']);dump(train,HERE/'training.json')
    val=base.evaluate(op,sets['val']); dump(val,HERE/'logged_val.json')
    pair=panel(op,ae);dump(pair,HERE/'contact8.json')
    old=torch.load(S/'reader_step.pt',weights_only=True)
    with torch.no_grad():op.ff.net[0].weight.copy_(old['ff.net.0.weight_after'])
    dump(panel(op,ae),HERE/'contact8_reader_only.json')
if __name__=='__main__':main()
