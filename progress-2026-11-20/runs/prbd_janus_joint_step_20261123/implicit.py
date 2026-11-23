"""VJP of factual normal-equation solution wrt its entering state and active FF parameter."""
import torch, math
from native_write import issue

def implicit_credit(op,window,actual,m,commit,w,theta):
    """Return total state cotangent, implicit theta cotangent and CG diagnostics (one root)."""
    with torch.enable_grad():
        x=m.detach().requires_grad_(True)
        ref=window[:,-1,0,-10:]
        def c(y):return op.values(op.append(window,y,ref))
        target=c(actual)
        g=c(op.canonical_obs(issue(op,window,x)))
        e=target-g
        cot=torch.zeros_like(g,requires_grad=True)
        jtc,=torch.autograd.grad(g,x,cot,create_graph=True,retain_graph=True)
        def jvp(v,cg=False):
            return torch.autograd.grad(jtc,cot,v,create_graph=cg,retain_graph=True)[0]
        def normal(v):
            jv=jvp(v).detach()
            return v+torch.autograd.grad(g,x,jv,retain_graph=True)[0].detach()
        rhs=w.detach()
        v=torch.zeros_like(rhs); r=rhs.clone(); p=r.clone()
        rr=r.double().square().sum().item(); rr0=rr; i=0
        while rr>rr0*1e-6 and i<160:
            z=normal(p); denom=(p.double()*z.double()).sum().item()
            if not (math.isfinite(denom) and denom>0):raise ArithmeticError('nonpositive adjoint CG')
            a=rr/denom;v=v+a*p;r=r-a*z;n=r.double().square().sum().item()
            p=r+(n/rr)*p;rr=n;i+=1
        res=float((rhs-normal(v)).double().norm())/max(math.sqrt(rr0),1e-30)
        u=(commit-m).detach();v=v.detach()
        jv=jvp(v,True);ju=jvp(u,True)
        # -v^T u in the constraint dual is constant in x,theta here.
        proxy=(jv*(e-ju)).sum()
        dx,dt=torch.autograd.grad(proxy,(x,theta))
    return (w.detach()+dx.detach()),dt.detach(),{'dual_iterations':i,'dual_relative_residual':res}
