"""Uncalibrated periodic finite-volume acid/quencher reaction-diffusion.
Conservative nested photon counts and finite candidate Pareto selection.
"""
from dataclasses import dataclass, replace
import numpy as np
from .contracts import finite, integer
from .continuous import Setpoints
from .topology_inverse import PhysicalTrial, config_at, settings_at, scaled_noise, upsample
from .stochastic import overlay_image, shot_exposure, stream, realize
from .optics import abbe
from .inverse import MaskGrid, mask_audit
from .stochastic_demo import MILD, STRESS

@dataclass(frozen=True)
class Kinetics:
    temperature_k: float=373.15
    seconds: float=60.
    acid_diffusion: float=8.
    quencher_diffusion: float=2.
    neutralization: float=.08
    acid_loss: float=.005
    deprotection: float=.05
    quencher_initial: float=.08
    steps: int=12
    def __post_init__(self):
        for k in ('temperature_k','seconds','acid_diffusion','quencher_diffusion','neutralization','acid_loss','deprotection','quencher_initial'):
            v=finite(getattr(self,k),k)
            if v<0 or (k=='seconds' and not 1<=v<=180) or (k=='temperature_k' and not 330<=v<=430) or (k=='quencher_initial' and v>2) or (k not in ('temperature_k','seconds','quencher_initial') and v>100): raise ValueError(k)
            object.__setattr__(self,k,v)
        integer(self.steps,'steps',1,512)
    def rates(self):
        # Illustrative activation energies in eV, separate for each mechanism.
        f=lambda ev:np.exp(ev/8.617333262e-5*(1/373.15-1/self.temperature_k))
        return (self.acid_diffusion*f(.45),self.quencher_diffusion*f(.40),self.neutralization*f(.30),self.acid_loss*f(.35),self.deprotection*f(.55))

def neutralize(a,q,kdt):
    """Exact A+Q -> inert, preserves A-Q and nonnegativity."""
    d=np.abs(a-q); small=np.minimum(a,q); z=np.exp(-kdt*d)
    phi=np.divide(-np.expm1(-kdt*d),d,out=np.full_like(d,kdt),where=d>1e-12)
    b=small*z/(1+small*phi)
    return b+np.maximum(a-q,0),b+np.maximum(q-a,0)

def solve(exposure,pitch,kin=Kinetics(),quencher=None):
    a=np.asarray(exposure,float).copy(); pitch=finite(pitch,'pitch',True)
    if a.ndim!=2 or not a.size or a.size>1048576 or not np.isfinite(a).all() or np.any(a<0): raise ValueError('exposure')
    q=np.full_like(a,kin.quencher_initial) if quencher is None else np.asarray(quencher,float).copy()
    if q.shape!=a.shape or not np.isfinite(q).all() or np.any(q<0): raise ValueError('quencher')
    da,dq,k,l,kp=kin.rates(); dt=kin.seconds/kin.steps
    # Exact semigroup of periodic five-point discrete Laplacian (not continuum spectral Laplacian).
    eig=-4*(np.sin(np.pi*np.fft.fftfreq(a.shape[0]))[:,None]**2+np.sin(np.pi*np.fft.rfftfreq(a.shape[1]))[None,:]**2)/pitch**2
    ka=np.exp(eig*da*dt/2); kq=np.exp(eig*dq*dt/2); loss=np.exp(-l*dt/2)
    def diff(x,h): return np.maximum(0,np.fft.irfft2(np.fft.rfft2(x)*h,s=x.shape,axes=(0,1)))
    integ=np.zeros_like(a)
    for _ in range(kin.steps):
        old=a; a=diff(a,ka)*loss; q=diff(q,kq); a,q=neutralize(a,q,k*dt); a=diff(a*loss,ka); q=diff(q,kq); integ+=dt*(old+a)/2
    return a,q,-np.expm1(-kp*integ)

def block_sum(a,factor):
    a=np.asarray(a); factor=integer(factor,'factor',1,256)
    if a.ndim!=2 or any(x%factor for x in a.shape): raise ValueError('shape')
    return a.reshape(a.shape[0]//factor,factor,a.shape[1]//factor,factor).sum(axis=(1,3))

def nested_photons(exposure,pitch,scale20,seed,factors=(1,2,4)):
    """Sample a finest-grid intensity once; exact integer aggregation at coarser pitches."""
    a=np.asarray(exposure,float); pitch=finite(pitch,'pitch',True); scale20=finite(scale20,'scale20',True)
    if a.ndim!=2 or not np.isfinite(a).all() or np.any(a<0): raise ValueError('exposure')
    scale=scale20*(pitch/20)**2; counts=stream(seed,'photons').poisson(a*scale)
    return {f:(block_sum(counts,f),block_sum(counts,f)/(scale*f*f)) for f in factors}

# A fixed development threshold derived once from a uniform reference exposure,
# NOT adjusted per temperature or fitted to test outcomes.
REFERENCE_THRESHOLD=float(solve(np.full((1,1),.35),20,Kinetics(steps=96))[2][0,0])

class ReactionTrial(PhysicalTrial):
    def __init__(self,*args,kinetics=Kinetics(),**kwargs):
        super().__init__(*args,**kwargs); self.kinetics=kinetics
    def expose(self,control):
        r=self.r; c=self.config; focus=r.disturbance.focus_nm+control.focus_nm
        if focus not in self._cache: self._cache[focus]=abbe(self.mask,focus,c.optics,self.settings)
        xy=(r.overlay_xy_nm[0]+control.x_nm,r.overlay_xy_nm[1]+control.y_nm)
        image=overlay_image(self._cache[focus],xy,self.pitch,r.noise.overlay_boundary)
        exp=image*(control.dose*r.disturbance.dose_multiplier)*r.dose_field
        sampled=shot_exposure(exp,r.noise.photons_per_unit,stream(r.seed,'photons'))
        self.exposures+=1
        return image,solve(sampled,self.pitch,self.kinetics)[2]>=np.clip(REFERENCE_THRESHOLD*r.threshold_field,0,1)

def objectives(rows):
    return (float(np.mean([r['iou'] for r in rows])),float(np.mean([1/(1+r['defects']) for r in rows])),float(np.mean([r['cd_within'] for r in rows])))

def pareto(values):
    v=np.asarray(values,float)
    if v.ndim!=2 or not v.shape[0] or not np.isfinite(v).all(): raise ValueError('values')
    return [i for i,x in enumerate(v) if not np.any(np.all(v>=x,axis=1)&np.any(v>x,axis=1))]

def choose(records):
    front=pareto([r['objectives'] for r in records]); idx=max(front,key=lambda i:(records[i]['strict'],records[i]['passed'],sum(records[i]['objectives'])/3,-i)); return idx,front

def fit(target,mask,seed,joint=True,rounds=2,kin=Kinetics(steps=8)):
    """Finite derivative-free coordinate search; all proposals evaluated on two fit seeds.
    Matched candidate count for recipe-only and joint. Pareto across fidelity/topology/CD.
    """
    g=MaskGrid((128,128),4); p=(g.initial(mask)>=.5).astype(float); cap=2*mask_audit(g.binary(p),4)['perimeter_pixel_edges']; rng=np.random.default_rng(seed); records=[]; states=[]
    def evaluate(p,d,t,s):
        b=replace(kin,temperature_k=t,seconds=s); rows=[r for i,n in enumerate((MILD,STRESS)) for r in ReactionTrial(target,g.binary(p),seed+i,n,kinetics=b).assess(Setpoints(d))]
        for e in range(3):
            a=[r for r in rows if r['etch']==e]; records.append(dict(dose=d,temperature_k=t,seconds=s,etch=e,objectives=objectives(a),passed=sum(r['passed'] for r in a),strict=sum(r['strict'] for r in a),perimeter=mask_audit(g.binary(p),4)['perimeter_pixel_edges'],rows=a)); states.append(p.copy())
    evaluate(p,1.6,373.15,60.)
    for j in range(rounds):
        i,_=choose(records); r=records[i]; p=states[i]; d,t,s=r['dose'],r['temperature_k'],r['seconds']; delta=1 if j%2==0 else -1
        evaluate(p,float(np.clip(d-.2, .65,1.6)),t,s); evaluate(p,d,t+delta*8,s); evaluate(p,d,t,s-delta*15)
        q=p.copy()
        if joint:
            # Prefer disagreement between public target and mask; random tie-breaking.
            err=np.abs(g.initial(target)-p); order=np.argsort(-(err+rng.uniform(0,.1,p.shape)).ravel());
            for ix in order:
                q=p.copy(); q.ravel()[ix]=1-q.ravel()[ix]
                if q.any() and mask_audit(g.binary(q),4)['perimeter_pixel_edges']<=cap: break
            else: q=p.copy()
        evaluate(q,float(np.clip(d-.1,.65,1.6)),t+delta*4,s)
    i,front=choose(records); r=records[i]; return g.binary(states[i]),r,dict(records=records,selected=i,front=front,recipes=2*len(records),perimeter_cap=cap)
