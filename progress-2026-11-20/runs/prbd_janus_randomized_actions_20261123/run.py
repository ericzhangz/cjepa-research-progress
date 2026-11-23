"""Blind two-program forecast; assigned program and actual future consumed only by score()."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from torchvision.transforms import Resize
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/p1a'))
from prbd_dino_arrival_native_probe import OUT,DEFAULT_CHECKPOINT,NativeArrival
sys.path.insert(0,str(OUT/'author_source'));sys.path.insert(0,str(ROOT/'runs/prbd_janus_finite_write_20261123'))
from native_write import issue,write
@torch.no_grad()
def encode(panel,pe):
    hub=Path(torch.hub.get_dir()); vis=torch.hub.load(str(hub/'facebookresearch_dinov2_main'),'dinov2_vits14',source='local',pretrained=False).eval().cuda()
    vis.load_state_dict(torch.load(hub/'checkpoints/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True));vis.requires_grad_(False)
    inputs=torch.from_numpy(panel['rgb']).flatten(0,1); patch=[]
    for images in inputs.split(8):
        inp=Resize(196)((images.permute(0,3,1,2).float().cuda()/255)*2-1)
        patch.append(vis.forward_features(inp)['x_norm_patchtokens'].cpu())
    patch=torch.cat(patch).reshape(32,8,196,384)
    public=torch.from_numpy(panel['proprio']).cuda().float()
    pp=pe((public-public.new_tensor([236.6155,264.5674,-2.93032027,2.54307914]))/public.new_tensor([101.1202,87.0112,74.84556075,74.14009094]))
    return torch.cat((patch,pp.cpu()[:,:,None,:].expand(-1,-1,196,-1)),-1)
@torch.no_grad()
def forecast(op,w,y,actions,m):
    east,north,hold=actions; paths=[]
    for cmd in (north,hold):
        win=op.append(w,y,east); win[:,-1,:,-10:]=cmd[:,None]
        predpath=[]
        for h in range(4):
            f=issue(op,win,m); predpath.append(op.canonical_obs(f)[0]);win=op.append(win,f[...,:394],cmd)
        paths.append(torch.stack(predpath))
    return torch.stack(paths)
def score(d0,d1,center,truth,north):
    # All tensors are float64 at scoring. No unobserved branch ground truth.
    z=(2 if north else -2)*(truth-center)
    a=0 if north else 1
    contrast=d0[0]-d0[1];change=(d1[0]-d1[1])-contrast
    x=2*(z-contrast)*change-change.square()
    def perpart(v):
        return {name:s.mean((-2,-1)).tolist() for name,s in [('all',v),('visual',v[...,:384]),('proprio',v[...,384:])]}
    return dict(gain=perpart(x),omit=perpart((d0[a]-truth).square()),write=perpart((d1[a]-truth).square()))
def run(panel_path,reader_path,extra=False):
    torch.manual_seed(0);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    raw=np.load(panel_path,allow_pickle=False);ck=torch.load(DEFAULT_CHECKPOINT,map_location='cpu',weights_only=False)
    pred=ck['predictor'].eval().cuda().requires_grad_(False);op=NativeArrival(SimpleNamespace(predictor=pred,num_hist=3))
    for att,_ in pred.transformer.layers:att.bias=att.bias.cuda()
    pe,ae=[ck[x].eval().cuda().requires_grad_(False) for x in ['proprio_encoder','action_encoder']];del ck
    obs=encode(raw,pe); del pe;torch.cuda.empty_cache()
    with torch.no_grad():
        cmd=torch.tensor([[.2,0],[0,-.2],[0,0]],device='cuda').unsqueeze(1).expand(-1,5,-1)
        acts=ae(((cmd-cmd.new_tensor([-.0087,.0068]))/cmd.new_tensor([.2019,.2002])).view(3,1,10))[:,0]
    east,north,hold=acts.split(1);ac=torch.stack((hold,hold,east),1)
    reader=torch.load(reader_path,map_location='cpu',weights_only=True);ff=op.ff.net[0].weight
    torch.testing.assert_close(ff.detach().cpu(),reader['ff.net.0.weight_before'],rtol=0,atol=0)
    rows=[];states=[];centers=[]
    if extra:
        for i in range(32):
            w=torch.cat((obs[i:i+1,:3].cuda(),ac[:,:,None].expand(-1,-1,196,-1)),-1); y=obs[i:i+1,3].cuda();m=w.new_zeros(1,16,1,64)
            centers.append(forecast(op,w,y,(east,north,hold),m).cpu().double().mean(0))
    for name in (['joint'] if extra else ['frozen','reader']):
        if name!='frozen':
            with torch.no_grad():ff.copy_(reader['ff.net.0.weight_after'])
        for i in range(32):
            w=torch.cat((obs[i:i+1,:3].cuda(),ac[:,:,None].expand(-1,-1,196,-1)),-1);y=obs[i:i+1,3].cuda();m=w.new_zeros(1,16,1,64)
            arrived,stats=write(op,w,y,m)
            f0=forecast(op,w,y,(east,north,hold),m).cpu().double()
            f1=forecast(op,w,y,(east,north,hold),arrived).cpu().double()
            if name=='frozen':centers.append(f0.mean(0))
            b=int(raw['north'][i])
            row=score(f0,f1,centers[i],obs[i,4:].double(),b)
            rows.append(dict(arm=name,root=i,north=b,source_contacts=int(raw['contacts'][i,3]),solver=stats,**row))
            states.append(arrived.cpu())
            if i%8==7: print(name,i+1,'of 32',flush=True)
    (HERE/('joint_rows.json' if extra else 'rows.json')).write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n',encoding='utf8')
    torch.save(torch.cat(states),HERE/('joint_states.pt' if extra else 'states.pt'))
def summarize(extra=False):
    rows=json.loads((HERE/('joint_rows.json' if extra else 'rows.json')).read_text())
    assert len(rows)==(32 if extra else 64);draw=np.random.default_rng(6112303).integers(0,32,size=(10000,32))
    out={'n':32,'assigned_north':sum(r['north'] for r in rows[:32]),'contact_at_source':sum(r['source_contacts']>0 for r in rows[:32]),'arms':{}}
    def compute(x):
        xb=x[draw].mean(1)
        return dict(mean=x.mean(0).tolist(),paired_CI95=np.quantile(xb,[.025,.975],axis=0).tolist())
    for name in (['joint'] if extra else ['frozen','reader']):
        arr=[r for r in rows if r['arm']==name];assert [r['root'] for r in arr]==list(range(32))
        s={};get=lambda k,sl:np.asarray([r[k][sl] for r in arr])
        for sl in ['all','visual','proprio']:
            x=get('gain',sl);y=get('omit',sl);z=get('write',sl);s[sl]=dict(gain=compute(x),omit=compute(y),write=compute(z),endpoint_gain=compute(y-z))
        flag=np.array([r['north'] for r in arr],dtype=bool)
        s['conditional_descriptive_gain']=dict(north=get('gain','all')[flag].mean(0).tolist(),hold=get('gain','all')[~flag].mean(0).tolist())
        s['max_normal_residual']=max(r['solver']['normal_relative_residual'] for r in arr)
        out['arms'][name]=s
    (HERE/('joint_summary.json' if extra else 'summary.json')).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--joint',action='store_true');ap.add_argument('--score-only',action='store_true');ap.add_argument('--panel',type=Path,default=HERE/'factual.npz');ap.add_argument('--reader',type=Path,default=ROOT/'runs/prbd_janus_single_track_20261123/reader_step.pt');args=ap.parse_args()
    if not args.score_only:run(args.panel,args.reader,args.joint)
    summarize(args.joint)
