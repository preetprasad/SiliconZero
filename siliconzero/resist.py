"""Uncalibrated spatial resist proxy: acid diffusion/loss, integrated bake, deprotection.
Mean-field fitting is deliberately distinct from sampled photon evaluation.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit, logsumexp
from .contracts import finite, integer
from .continuous import Setpoints
from .stochastic import overlay_image, shot_exposure, stream
from .optics import abbe
from .topology_inverse import PhysicalTrial, connectivity_loss, cd_probes, config_at, settings_at, upsample, scaled_noise
from .stochastic_inverse import StochasticInverse, ensemble
from .inverse import MaskGrid, _unit, optimise, mask_audit, Objective
from .stochastic_demo import MILD, STRESS

@dataclass(frozen=True)
class Bake:
    diffusion_nm2_s: float=8.
    seconds: float=60.
    loss_s: float=.005
    rate: float=3.
    quadrature: int=6
    boundary: str='periodic'
    def __post_init__(self):
        for k in ('diffusion_nm2_s','seconds','loss_s','rate'):
            v=finite(getattr(self,k),k)
            if v<0 or (k in ('seconds','rate') and v<=0): raise ValueError(k)
            object.__setattr__(self,k,v)
        integer(self.quadrature,'quadrature',1,64)
        if self.boundary not in ('periodic','zero'): raise ValueError('boundary')
    def operator(self,a,pitch):
        """Time-averaged acid concentration, midpoint quadrature; symmetric kernel.
        A(t)=exp(-loss*t) G(sqrt(2Dt))*A(0). Zero exterior is a padded
        convolution approximation, not an absorbing PDE boundary solution.
        """
        a=np.asarray(a,float); pitch=finite(pitch,'pitch',True)
        if a.ndim!=2 or not np.isfinite(a).all(): raise ValueError('array')
        out=np.zeros_like(a); mode='wrap' if self.boundary=='periodic' else 'constant'
        for t in (np.arange(self.quadrature)+.5)*self.seconds/self.quadrature:
            s=np.sqrt(2*self.diffusion_nm2_s*t)/pitch
            if s>100: raise ValueError('diffusion kernel exceeds limit')
            out+=np.exp(-self.loss_s*t)*(gaussian_filter(a,s,mode=mode) if s else a)/self.quadrature
        return out
    def response(self,exposure,pitch):
        acid=self.operator(exposure,pitch); return -np.expm1(-self.rate*acid)
    def adjoint(self,exposure,cotangent,pitch):
        acid=self.operator(exposure,pitch); return self.operator(np.asarray(cotangent)*self.rate*np.exp(-self.rate*acid),pitch)
    def develop(self,exposure,threshold,pitch):
        # Equivalent monotonic deprotection comparison, avoids saturation roundoff.
        return self.operator(exposure,pitch)>=threshold

class CoupledTrial(PhysicalTrial):
    def __init__(self,*args,bake=Bake(),**kwargs):
        super().__init__(*args,**kwargs); self.bake=bake
    def expose(self,control):
        r=self.r; c=self.config; focus=r.disturbance.focus_nm+control.focus_nm
        if focus not in self._cache:
            if len(self._cache)>=128: self._cache.clear()
            self._cache[focus]=abbe(self.mask,focus,c.optics,self.settings)
        xy=(r.overlay_xy_nm[0]+control.x_nm,r.overlay_xy_nm[1]+control.y_nm)
        image=overlay_image(self._cache[focus],xy,c.grid.pixel_nm,r.noise.overlay_boundary)
        sampled=shot_exposure(image*(control.dose*r.disturbance.dose_multiplier)*r.dose_field,r.noise.photons_per_unit,stream(r.seed,'photons'))
        self.exposures+=1
        return image,self.bake.develop(sampled,c.optics.resist_threshold*r.threshold_field,self.pitch)

def balanced_loss(p,target,pitch,probes=None):
    """Soft IoU + local connectivity + target-centred line-mass CD surrogate.
    CD line mass uses a fixed +/-40nm margin, not contiguous printed run width.
    """
    t=np.asarray(target,bool); p=np.asarray(p,float)
    inter=np.sum(p[t]); union=t.sum()+p[~t].sum(); iou=inter/union
    grad=np.where(t,-1/union,inter/union**2)*.5
    l,g=connectivity_loss(p,t,pitch,.5); val=.5*(1-iou)+.3*l; grad+=.3*g
    probes=cd_probes(t,pitch) if probes is None else probes
    cd=0.; n=len(probes)
    for axis,row,center,width in probes:
        a=p if axis==0 else p.T; z=grad if axis==0 else grad.T
        lo=max(0,center-width//2-round(40/pitch)); hi=min(a.shape[1],center+(width+1)//2+round(40/pitch)); scale=max(width,1)
        diff=(a[row,lo:hi].sum()-width)/scale; cd+=diff**2/n; z[row,lo:hi]+=.2*2*diff/(scale*n)
    return float(val+.2*cd),grad

class ResistInverse(StochasticInverse):
    def __init__(self,*a,bake=Bake(),**kw):
        super().__init__(*a,**kw); self.bake=bake; self.probes=cd_probes(self.target,self.config.grid.pixel_nm)
    def value_grad(self,params,*,gradient=True):
        self.calls+=1; self.gradient_calls+=int(gradient); p=_unit(params,self.grid.parameter_shape); m=self.grid.expand(p); sp=np.fft.fft2(self._pad(m)); o=self.objective; pitch=self.config.grid.pixel_nm; losses=[]; grads=[]
        for r,k,s in zip(self.realizations,self.kernels,self.shifts):
            u=np.fft.ifft2(sp*k,axes=(-2,-1)); I=self._crop(np.sum(abs(u)**2,axis=0)); factor=self.control.dose*r.disturbance.dose_multiplier*r.dose_field; E=(s@I.ravel()).reshape(m.shape)*factor
            chem=self.bake.response(E,pitch); threshold=-np.expm1(-self.bake.rate*self.config.optics.resist_threshold*r.threshold_field); prob=expit(o.slope*(chem-threshold)); loss,dp=balanced_loss(prob,self.target,pitch,self.probes); losses.append(loss)
            if gradient:
                q0=self.bake.adjoint(E,dp*o.slope*prob*(1-prob),pitch); q=(s.T@(q0*factor).ravel()).reshape(m.shape); adj=np.fft.ifft2(np.fft.fft2(self._pad(q)*u,axes=(-2,-1))*k.conj(),axes=(-2,-1)); grads.append(2*self._crop(adj.real.sum(axis=0)))
        losses=np.array(losses); w=np.exp(o.risk*losses-logsumexp(o.risk*losses)) if o.risk else np.full(len(losses),1/len(losses)); cost=float((logsumexp(o.risk*losses)-np.log(len(losses)))/o.risk) if o.risk else float(losses.mean()); g=sum((a*b for a,b in zip(w,grads)),start=np.zeros_like(m))
        for axis in (0,1):
            delta=np.diff(m,axis=axis); norm=np.sqrt(delta**2+o.tv_epsilon**2); scale=o.tv*20/pitch; cost+=scale*float((norm-o.tv_epsilon).sum())/m.size
            if gradient:
                v=scale*delta/norm/m.size
                if axis==0: g[:-1]-=v; g[1:]+=v
                else: g[:,:-1]-=v; g[:,1:]+=v
        cost+=o.binary*float(np.mean(m*(1-m)))
        if gradient: g+=o.binary*(1-2*m)/m.size
        return cost,self.grid.reduce(g) if gradient else None

def utility(rows):
    return float(np.mean([.55*r['iou']+.25*r['cd_within']+.20/(1+r['defects'])+.15*r['strict'] for r in rows]))

def fit_balanced(target,initial,seed,bake,steps=8,polish=4):
    grid=MaskGrid((128,128),4); t=upsample(target,2); p=(MaskGrid((64,64),2).initial(initial)>=.5).astype(float); cfg=config_at(10); rs=tuple(ensemble(cfg,seed+i,1,scaled_noise(MILD if i%2==0 else STRESS,10))[0] for i in range(4)); problem=ResistInverse(t,grid,rs,config=cfg,settings=settings_at(10),bake=bake)
    cap=2*mask_audit(grid.binary(p),4)['perimeter_pixel_edges']; valid=lambda q:q.any() and mask_audit(grid.binary(q),4)['perimeter_pixel_edges']<=cap
    q,trace=optimise(problem,p.clip(.02,.98),steps=steps,learning_rate=.07); q=(q>=.5).astype(float)
    def assess(q):
        rows=[r for i in range(4) for r in CoupledTrial(t,grid.binary(q),seed+100+i,MILD if i%2==0 else STRESS,bake=bake).assess(Setpoints())]; return max((utility([r for r in rows if r['etch']==e]),e) for e in range(3))
    best,e=assess(p); start=best; count=1
    if valid(q):
        v,j=assess(q); count+=1
        if v>best: p,best,e=q,v,j
    _,g=problem.value_grad(p); accepted=0; checked=0
    for ix in np.argsort((g*(1-2*p)).ravel(),kind='stable'):
        if checked>=polish: break
        q=p.copy(); q.ravel()[ix]=1-q.ravel()[ix]
        if not valid(q): continue
        v,j=assess(q); checked+=1; count+=1
        if v>best: p,best,e=q,v,j; accepted+=1
    return grid.binary(p),e,dict(start_utility=start,final_utility=best,accepted_flips=accepted,selection_recipes=12*count,objective_calls=problem.calls,gradient_calls=problem.gradient_calls,trace=trace)
