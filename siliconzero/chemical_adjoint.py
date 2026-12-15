"""Discrete reverse-mode adjoint of the periodic split chemical solver.
Temperature ramps are prescribed; adjoints are with respect to initial acid and
quencher, not temperature. All concentrations and kinetics are uncalibrated.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit, logsumexp
from .contracts import finite
from .reaction import Kinetics, neutralize, ReactionTrial, REFERENCE_THRESHOLD, objectives, pareto
from .stochastic_inverse import StochasticInverse
from .inverse import _unit
from .resist import balanced_loss
from .stochastic import overlay_image, shot_exposure, stream
from .optics import abbe

@dataclass(frozen=True)
class Ramp:
    start_k: float=365.15
    end_k: float=381.15
    def __post_init__(self):
        for name in ('start_k','end_k'):
            x=finite(getattr(self,name),name)
            if not 330<=x<=430: raise ValueError(name)
            object.__setattr__(self,name,x)
    def at(self,fraction):
        if not 0<=fraction<=1: raise ValueError('fraction')
        return self.start_k+(self.end_k-self.start_k)*fraction

def neutral_adjoint(a,q,kdt,ga,gq):
    """VJP of exact local reaction. Stable equal-concentration limit."""
    d=np.abs(a-q); s=np.minimum(a,q); z=np.exp(-kdt*d); x=kdt*d
    phi=np.divide(-np.expm1(-x),d,out=np.full_like(d,kdt),where=d>1e-12)
    # derivative of phi, with series at small x (avoids cancellation).
    derivative=np.empty_like(d); small=x<1e-4
    derivative[small]=kdt*kdt*(-.5+x[small]/3-x[small]**2/8+x[small]**3/30)
    derivative[~small]=(z[~small]*(1+x[~small])-1)/d[~small]**2
    den=1+s*phi; b=s*z/den
    bs=z/den**2; bd=-kdt*b-b*s*derivative/den
    common=ga+gq; ds=common*bs
    high=a>=q; dd=common*bd+np.where(high,ga,gq)
    return np.where(high,dd,ds-dd),np.where(high,ds-dd,dd)

class ChemicalSolver:
    def __init__(self,shape,pitch,kin=Kinetics(),ramp=None):
        self.shape=tuple(shape); self.pitch=finite(pitch,'pitch',True); self.kin=kin
        if len(shape)!=2 or min(shape)<=0 or np.prod(shape)>1048576 or np.prod(shape)*kin.steps>16000000: raise ValueError('shape')
        self.dt=kin.seconds/kin.steps; self.ramp=ramp or Ramp(kin.temperature_k,kin.temperature_k)
        if not isinstance(self.ramp,Ramp): raise ValueError('ramp')
        eig=-4*(np.sin(np.pi*np.fft.fftfreq(shape[0]))[:,None]**2+np.sin(np.pi*np.fft.rfftfreq(shape[1]))[None,:]**2)/pitch**2
        self.ops=[]
        for j in range(kin.steps):
            da,dq,k,l,kp=replace(kin,temperature_k=self.ramp.at((j+.5)/kin.steps)).rates()
            self.ops.append((np.exp(eig*da*self.dt/2),np.exp(eig*dq*self.dt/2),k*self.dt,np.exp(-l*self.dt/2),kp))
    def diffuse(self,a,h): return np.fft.irfft2(np.fft.rfft2(a)*h,s=self.shape,axes=(0,1))
    def forward(self,exposure,quencher=None,tape=False):
        a=np.asarray(exposure,float).copy(); q=np.full_like(a,self.kin.quencher_initial) if quencher is None else np.asarray(quencher,float).copy()
        if any(v.shape!=self.shape or not np.isfinite(v).all() or (v<0).any() for v in (a,q)): raise ValueError('concentrations')
        integral=np.zeros_like(a); states=[]
        for ha,hq,k,l,kp in self.ops:
            old=a; aa=self.diffuse(a,ha); qq=self.diffuse(q,hq); ar=np.maximum(aa,0)*l; qr=np.maximum(qq,0)
            an,qn=neutralize(ar,qr,k); af=self.diffuse(an*l,ha); qf=self.diffuse(qn,hq); a=np.maximum(af,0); q=np.maximum(qf,0)
            integral+=kp*self.dt*(old+a)/2
            if tape: states.append((aa>=0,qq>=0,ar,qr,af>=0,qf>=0))
        return a,q,-np.expm1(-integral), (states,np.exp(-integral)) if tape else None
    def adjoint(self,tape,cotangent):
        states,survival=tape; g=np.asarray(cotangent,float)*survival
        if g.shape!=self.shape or not np.isfinite(g).all() or len(states)!=len(self.ops): raise ValueError('tape/cotangent')
        ga=np.zeros_like(g); gq=np.zeros_like(g)
        for (ha,hq,k,l,kp),(ma,mq,ar,qr,fa,fq) in zip(reversed(self.ops),reversed(states)):
            v=kp*self.dt/2*g; ga+=v
            ga=self.diffuse(ga*fa,ha)*l; gq=self.diffuse(gq*fq,hq)
            ga,gq=neutral_adjoint(ar,qr,k,ga,gq)
            ga=self.diffuse(ga*l*ma,ha)+v; gq=self.diffuse(gq*mq,hq)
        return ga,gq

class RampTrial(ReactionTrial):
    def __init__(self,*args,ramp=None,**kwargs):
        super().__init__(*args,**kwargs); self.ramp=ramp
    def expose(self,control):
        r=self.r; c=self.config; focus=r.disturbance.focus_nm+control.focus_nm
        if focus not in self._cache: self._cache[focus]=abbe(self.mask,focus,c.optics,self.settings)
        image=overlay_image(self._cache[focus],(r.overlay_xy_nm[0]+control.x_nm,r.overlay_xy_nm[1]+control.y_nm),self.pitch,r.noise.overlay_boundary)
        sampled=shot_exposure(image*control.dose*r.disturbance.dose_multiplier*r.dose_field,r.noise.photons_per_unit,stream(r.seed,'photons'))
        self.exposures+=1
        return image,ChemicalSolver(sampled.shape,self.pitch,self.kinetics,self.ramp).forward(sampled)[2]>=np.clip(REFERENCE_THRESHOLD*r.threshold_field,0,1)

class ChemicalInverse(StochasticInverse):
    """Mean-field nonlinear resist objective; no differentiation through Poisson draws."""
    def __init__(self,*args,kin=Kinetics(steps=8),ramp=None,**kwargs):
        super().__init__(*args,**kwargs); from .topology_inverse import cd_probes
        self.solver=ChemicalSolver(self.grid.shape,self.config.grid.pixel_nm,kin,ramp); self.probes=cd_probes(self.target,self.config.grid.pixel_nm)
    def value_grad(self,params,*,gradient=True):
        self.calls+=1; self.gradient_calls+=int(gradient); m=self.grid.expand(_unit(params,self.grid.parameter_shape)); sp=np.fft.fft2(self._pad(m)); o=self.objective; pitch=self.config.grid.pixel_nm; losses=[]; grads=[]
        for r,k,s in zip(self.realizations,self.kernels,self.shifts):
            u=np.fft.ifft2(sp*k,axes=(-2,-1)); intensity=self._crop(np.sum(abs(u)**2,axis=0)); factor=self.control.dose*r.disturbance.dose_multiplier*r.dose_field; E=(s@intensity.ravel()).reshape(m.shape)*factor
            _,_,chem,tape=self.solver.forward(E,tape=gradient); prob=expit(o.slope*(chem-np.clip(REFERENCE_THRESHOLD*r.threshold_field,0,1))); loss,dp=balanced_loss(prob,self.target,pitch,self.probes); losses.append(loss)
            if gradient:
                dE,_=self.solver.adjoint(tape,dp*o.slope*prob*(1-prob)); q=(s.T@(dE*factor).ravel()).reshape(m.shape); adj=np.fft.ifft2(np.fft.fft2(self._pad(q)*u,axes=(-2,-1))*k.conj(),axes=(-2,-1)); grads.append(2*self._crop(adj.real.sum(axis=0)))
        losses=np.asarray(losses); z=o.risk*(losses-losses.max()); weights=np.exp(z-logsumexp(z)); cost=float(losses.max()+(logsumexp(z)-np.log(len(z)))/o.risk) if o.risk else float(losses.mean()); g=sum((w*v for w,v in zip(weights,grads)),start=np.zeros_like(m))
        for axis in (0,1):
            delta=np.diff(m,axis=axis); norm=np.sqrt(delta**2+o.tv_epsilon**2); scale=o.tv*20/pitch; cost+=scale*float((norm-o.tv_epsilon).sum())/m.size
            if gradient:
                v=scale*delta/norm/m.size
                if axis==0: g[:-1]-=v; g[1:]+=v
                else: g[:,:-1]-=v; g[:,1:]+=v
        cost+=o.binary*float(np.mean(m*(1-m)))
        if gradient: g+=o.binary*(1-2*m)/m.size
        return cost,self.grid.reduce(g) if gradient else None

PARAMETERS=('acid_diffusion','quencher_diffusion','neutralization','acid_loss','deprotection')
def calibrate(experiments,initial=Kinetics(steps=12),parameters=PARAMETERS):
    """Fit positive reference rates in log coordinates to deprotection arrays.
    Each experiment: exposure, measured, pitch, ramp, seconds, sigma.
    Singular values refer to the whitened residual Jacobian in log coordinates.
    """
    if not experiments or not parameters or len(set(parameters))!=len(parameters) or any(p not in PARAMETERS for p in parameters): raise ValueError('calibration')
    x0=np.log([getattr(initial,p) for p in parameters]);
    if not np.isfinite(x0).all(): raise ValueError('positive initial rates')
    def residual(x):
        k=replace(initial,**dict(zip(parameters,np.exp(x)))); parts=[]
        for e in experiments:
            a=np.asarray(e['exposure'],float); y=np.asarray(e['measured'],float); sd=finite(e['sigma'],'sigma',True)
            if y.shape!=a.shape or not np.isfinite(y).all(): raise ValueError('measured')
            pred=ChemicalSolver(a.shape,e['pitch'],replace(k,seconds=e['seconds']),e['ramp']).forward(a)[2]; parts.append(((pred-y)/sd).ravel())
        return np.concatenate(parts)
    result=least_squares(residual,x0,bounds=(x0-np.log(10),np.minimum(x0+np.log(10),np.log(100.))),max_nfev=70,diff_step=1e-4)
    s=np.linalg.svd(result.jac,compute_uv=False); rank=int(np.sum(s>s[0]*1e-6)) if s[0]>0 else 0
    return replace(initial,**dict(zip(parameters,np.exp(result.x)))),dict(parameters=list(parameters),singular_values=s.tolist(),rank=rank,condition=float(s[0]/s[-1]) if s[-1]>0 else None,rmse_whitened=float(np.sqrt(np.mean(result.fun**2))),nfev=result.nfev,success=bool(result.success),at_bound=bool(np.any(result.active_mask)))

def robust_select(records):
    """Pareto on means and worst regime fidelity, strict acceptance then balanced utility."""
    front=pareto([r['objectives'] for r in records]); idx=max(front,key=lambda i:(records[i]['strict'],records[i]['passed'],np.mean(records[i]['objectives']),-i)); return idx,front
