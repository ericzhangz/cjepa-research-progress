"""Verify the randomized contrast score by summing both possible assignments on analytic arrays."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import score
y=torch.arange(2*4*2*394,dtype=torch.float64).reshape(2,4,2,394)/710.
d0=y.sin();d1=y.cos();c=1+y.mean(0).square()
a=score(d0,d1,c,y[0],True);b=score(d0,d1,c,y[1],False)
expected=((y[0]-y[1]-d0[0]+d0[1]).square()-(y[0]-y[1]-d1[0]+d1[1]).square()).mean((-2,-1))
actual=(torch.tensor(a['gain']['all'],dtype=torch.float64)+torch.tensor(b['gain']['all'],dtype=torch.float64))/2
torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
print('risk identity verified; max deviation',float((actual-expected).abs().max()))
