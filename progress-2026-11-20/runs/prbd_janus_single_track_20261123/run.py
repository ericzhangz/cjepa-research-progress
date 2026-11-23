"""One locked offline reader step, two causal factual writes. See PROTOCOL.md."""
import gc, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import cv2, numpy as np, torch
from torchvision.transforms import Resize, CenterCrop, Normalize, Compose
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/p1a'))
from prbd_dino_arrival_native_probe import OUT, DEFAULT_CHECKPOINT, NativeArrival
sys.path.insert(0, str(OUT/'author_source'))
sys.path.insert(0, str(ROOT/'runs/prbd_janus_finite_write_20261123'))
from native_write import issue, write
ASSET = Path(os.environ.get('PRBD_ASSETS', 'D:/intern-exercise/v3_implementation_20261003/official_assets'))
DATA = ASSET/'extracted_datasets/pusht_noise'
IDS={'train':(0,1000,2000,3000),'val':tuple(range(8,16))}
ART=HERE/'scores.json'

@torch.no_grad()
def encode(split, vis, pe, ae):
    ids=IDS[split]
    def take(name, indexes):
        obj=torch.load(DATA/split/name,map_location='cpu',weights_only=True)
        return torch.stack([obj[i,indexes].clone() for i in ids])
    ix=list(range(0,51,5))
    public=torch.cat((take('states.pth',ix)[...,:2],take('velocities.pth',ix)),-1).float()
    actions=take('rel_actions.pth',slice(0,50)).float().reshape(len(ids),10,5,2)/100
    p=(public-public.new_tensor([236.6155,264.5674,-2.93032027,2.54307914]))/public.new_tensor([101.1202,87.0112,74.84556075,74.14009094])
    a=((actions-actions.new_tensor([-.0087,.0068]))/actions.new_tensor([.2019,.2002])).flatten(-2)
    norm=Compose([Resize(224),CenterCrop(224),Normalize([.5]*3,[.5]*3),Resize(196)])
    data={}
    for ix_ep,ep in enumerate(ids):
        path=DATA/split/'obses'/f'episode_{ep:03d}.mp4'
        cap=cv2.VideoCapture(str(path)); rgb=[]
        for t in range(51):
            ok,frame=cap.read()
            if not ok: raise RuntimeError((path,t))
            if t%5==0: rgb.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        cap.release()
        image=norm(torch.from_numpy(np.stack(rgb)).permute(0,3,1,2).float()/255)
        patches=torch.cat([vis.forward_features(x.cuda())['x_norm_patchtokens'] for x in image.split(4)])
        obs=torch.cat((patches,pe(p[ix_ep:ix_ep+1].cuda())[0,:,None,:].expand(-1,196,-1)),dim=-1)
        act=ae(a[ix_ep:ix_ep+1].cuda())[0]
        data[ep]=(obs.cpu(),act.cpu(),actions[ix_ep].cpu())
        if split=='train' and ep==0: torch.save(data[ep],HERE/'first_train_input.pt')
    return data

def window(obs,act,t):
    return torch.cat((obs[t-2:t+1],act[t-2:t+1,None].expand(-1,196,-1)),-1).unsqueeze(0)
def rollout(op,obs,act,t,m):
    w=window(obs,act,t); yh=[]
    for h in range(4):
        pred=issue(op,w,m); yh.append(op.canonical_obs(pred)[0])
        if h<3: w=op.append(w,pred[...,:394],act[t+h+1:t+h+2])
    return torch.stack(yh)
def state(op,obs,act,t,m): return write(op,window(obs,act,t-1),obs[t:t+1],m)
def summarize(path,truth):
    err=(path.detach()-truth).double().square()
    return {k:v.cpu().tolist() for k,v in [('MSE',err.mean((1,2))),('visual_MSE',err[...,:384].mean((1,2))),('proprio_MSE',err[...,384:].mean((1,2)))]}
def train(op,trainset):
    par=op.ff.net[0].weight; total=0; par.requires_grad_(True)
    for ep,(obs,act,_) in trainset.items():
        obs=obs.cuda();act=act.cuda();zero=obs.new_zeros(1,16,1,64)
        a,_=state(op,obs,act,3,zero)
        b,_=state(op,obs,act,6,a)
        for t,mm in ((3,a),(6,b)):
            yy=rollout(op,obs,act,t,mm.detach())
            term=(yy-obs[t+1:t+5]).square().mean()/(2*len(trainset))
            term.backward();total+=term.item();del yy,term
        print('train gradient',ep, flush=True)
    old=par.detach().clone()
    if not torch.isfinite(par.grad).all(): raise ArithmeticError('nonfinite gradient')
    grad=par.grad.detach().clone();par.grad=None
    with torch.no_grad(): par.sub_(grad)
    par.requires_grad_(False)
    torch.save({'ff.net.0.weight_before':old.cpu(),'ff.net.0.weight_after':par.cpu(),'gradient':grad.cpu()},HERE/'reader_step.pt')
    return {'parameter_count':par.numel(),'gradient_norm':grad.norm().item(),'parameter_step_norm':(par-old).norm().item(),'initial_loss':total}
def evaluate(op,valset):
    arms={}
    for ep,(obs,act,raw) in valset.items():
        obs=obs.cuda();act=act.cuda();zero=obs.new_zeros(1,16,1,64)
        a,trace1=state(op,obs,act,3,zero)
        b,trace2=state(op,obs,act,6,zero)
        ab,trace12=state(op,obs,act,6,a)
        row={'stats':[trace1,trace2,trace12],'scores':{},'state_RMS':[x.square().mean().sqrt().item() for x in (a,b,ab)],'raw_action_norm_by_block':raw.square().sum(-1).sqrt().mean(-1).tolist()}
        with torch.no_grad():
            for label,t,mm in [('first0',3,zero),('first1',3,a),('00',6,zero),('10',6,a),('01',6,b),('11',6,ab)]:
                row['scores'][label]=summarize(rollout(op,obs,act,t,mm),obs[t+1:t+5])
        arms[ep]=row
        print('val',ep,row['scores']['11']['MSE'][-1],flush=True)
    return arms
def main():
    assert (HERE/'PROTOCOL.md').is_file()
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(0)
    ck=torch.load(DEFAULT_CHECKPOINT,map_location='cpu',weights_only=False);pu=ck['predictor'].eval().cuda().requires_grad_(False)
    for attn,_ in pu.transformer.layers: attn.bias=attn.bias.cuda()
    pe,ae=[ck[k].eval().cuda().requires_grad_(False) for k in ('proprio_encoder','action_encoder')];del ck;gc.collect()
    cached=Path(torch.hub.get_dir())
    vis=torch.hub.load(str(cached/'facebookresearch_dinov2_main'),'dinov2_vits14',source='local',pretrained=False)
    vis.load_state_dict(torch.load(cached/'checkpoints/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True))
    vis=vis.eval().cuda().requires_grad_(False)
    datasets={s:encode(s,vis,pe,ae) for s in IDS}; del vis,pe,ae;torch.cuda.empty_cache()
    op=NativeArrival(SimpleNamespace(predictor=pu,num_hist=3))
    result={'episodes':IDS,'frozen':evaluate(op,datasets['val'])}
    (HERE/'frozen.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    result['step']=train(op,datasets['train'])
    result['one_reader_step']=evaluate(op,datasets['val'])
    ART.write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__': main()
