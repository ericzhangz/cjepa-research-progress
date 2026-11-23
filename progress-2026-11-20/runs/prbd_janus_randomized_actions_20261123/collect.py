"""Physical environment: single fair-coin action program per stratum-free root, no paired truth."""
import os,sys,importlib.util
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/p1a'))
from prbd_dino_arrival_native_probe import OUT
def main():
    os.environ['SDL_VIDEODRIVER']='dummy';os.environ['PYGAME_HIDE_SUPPORT_PROMPT']='1'
    sp=importlib.util.spec_from_file_location('official_dino_pusht',OUT/'author_source/env/pusht/pusht_env.py')
    env_mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(env_mod)
    rng=np.random.default_rng(6112301);coin=np.random.default_rng(6112302).integers(0,2,size=32)
    table={k:[] for k in ['scene','rgb','proprio','state','contacts']}
    for i,b in enumerate(coin):
        x,y=rng.uniform([185,190],[235,245]);ang=rng.uniform(-.15,.15)
        row=dict(scene=[x-40,y+48,x,y,ang,0,0])
        env=env_mod.PushTEnv(reset_to_state=np.array(row['scene']),with_velocity=True,with_target=True,relative=True,action_scale=100)
        env.seed(6112301+i)
        try:
            obs,state=env.reset();row.update(rgb=[obs['visual']],proprio=[obs['proprio']],state=[state],contacts=[0])
            prog=[0,-.2] if b else [0,0]
            for cmd in ([[0,0],[0,0],[.2,0]]+[prog]*4):
                contacts=0
                for t in range(5):
                    obs,_,_,info=env.step(cmd);contacts+=info['n_contacts']
                for k,v in [('rgb',obs['visual']),('proprio',obs['proprio']),('state',info['state']),('contacts',contacts)]:row[k].append(v)
            for k in table:table[k].append(row[k])
        finally:env.close()
    np.savez_compressed(HERE/'factual.npz',north=coin,**{k:np.array(v) for k,v in table.items()});print('north/hold',coin.sum(),32-coin.sum(),flush=True)
if __name__=='__main__':main()
