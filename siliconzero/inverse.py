"""Inverse lithography for real amplitude masks; analytic discrete adjoints.

Uses MVP 0.3's exact discrete source transfer functions, optionally SOCS.
Manufacturing constraints are tile-grid and binary-mask proxies, not foundry DRC.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit, logsumexp, ndtr
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import distance_transform_edt, binary_opening, binary_closing
from .contracts import finite, integer, frozen_array, Disturbance
from .physics import Optics, metrics, develop, etch_proxy
from .optics import ImagingConfig, transfer_stack, compile_socs
from .verification import topology, Acceptance


def _unit(x, shape=None):
    a=np.asarray(x)
    if a.ndim!=2 or not a.size or a.dtype.kind not in 'buif' or not np.isfinite(a).all() or np.any((a<0)|(a>1)) or (shape is not None and a.shape!=shape):
        raise ValueError('Expected real finite 2-D array in [0,1] of expected shape')
    return a.astype(float)

@dataclass(frozen=True)
class MaskGrid:
    shape: tuple[int,int]
    tile: int=1
    def __post_init__(self):
        t=integer(self.tile,'tile',1); s=tuple(integer(n,'shape',1) for n in self.shape)
        if len(s)!=2 or any(n%t for n in s): raise ValueError('Shape must be divisible by tile')
        object.__setattr__(self,'shape',s); object.__setattr__(self,'tile',t)
    @property
    def parameter_shape(self): return tuple(n//self.tile for n in self.shape)
    def expand(self,params):
        a=_unit(params,self.parameter_shape)
        return a.repeat(self.tile,0).repeat(self.tile,1)
    def reduce(self,grid):
        a=np.asarray(grid,dtype=float)
        if a.shape!=self.shape or not np.isfinite(a).all(): raise ValueError('Invalid grid')
        r,c=self.parameter_shape; t=self.tile
        return a.reshape(r,t,c,t).sum(axis=(1,3))
    def initial(self,mask): return self.reduce(_unit(mask,self.shape))/self.tile**2
    def binary(self,params): return self.expand((_unit(params,self.parameter_shape)>=.5).astype(float)).astype(bool)

@dataclass(frozen=True)
class Objective:
    slope: float=18.
    tv: float=.01
    binary: float=.01
    risk: float=0.
    tv_epsilon: float=.01
    def __post_init__(self):
        for name in ('slope','tv','binary','risk','tv_epsilon'):
            v=finite(getattr(self,name),name)
            if v<0 or (name in ('slope','tv_epsilon') and v==0): raise ValueError('Invalid objective coefficient')
            object.__setattr__(self,name,v)

class InverseProblem:
    """Fixed optics and dose, optimise bounded real-valued tile amplitudes.

    Corner risk is mean if risk=0, otherwise normalized log-sum-exp.
    Source kernels are precomputed per focus; padding's transpose is cropping.
    """
    def __init__(self,target,grid,settings=ImagingConfig(),optics=Optics(),corners=(Disturbance(0,1),),dose=1.3,objective=Objective(),rank=None):
        if not isinstance(grid,MaskGrid) or not isinstance(objective,Objective): raise TypeError('Invalid configuration')
        self.target=frozen_array(_unit(target,grid.shape),binary=True); self.grid=grid; self.settings=settings; self.optics=optics; self.dose=finite(dose,'dose',True); self.objective=objective
        self.corners=tuple(corners)
        if not self.corners or len(self.corners)>100 or not all(isinstance(c,Disturbance) for c in self.corners): raise ValueError('Expected 1–100 corners')
        self.kernels={}
        for f in sorted({c.focus_nm for c in self.corners}):
            k=transfer_stack(grid.shape,optics,settings,f) if rank is None else compile_socs(grid.shape,f,optics,settings,rank).kernels
            self.kernels[f]=np.frombuffer(k.tobytes(),dtype=k.dtype).reshape(k.shape)
        self.pad=settings.pad_pixels
    def _pad(self,a): return np.pad(a,self.pad) if self.pad else a
    def _crop(self,a): return a[self.pad:-self.pad,self.pad:-self.pad] if self.pad else a
    def intensities(self,params):
        spectrum=np.fft.fft2(self._pad(self.grid.expand(params)))
        return {f:self._crop(np.sum(abs(np.fft.ifft2(spectrum*k,axes=(-2,-1)))**2,axis=0)) for f,k in self.kernels.items()}
    def value_grad(self,params,*,gradient=True):
        p=_unit(params,self.grid.parameter_shape); m=self.grid.expand(p); spectrum=np.fft.fft2(self._pad(m)); o=self.objective
        fields={f:np.fft.ifft2(spectrum*k,axes=(-2,-1)) for f,k in self.kernels.items()}
        images={f:self._crop(np.sum(abs(u)**2,axis=0)) for f,u in fields.items()}
        losses=[]; image_grads=[]
        for c in self.corners:
            d=self.dose*c.dose_multiplier; r=expit(o.slope*(d*images[c.focus_nm]-self.optics.resist_threshold)); diff=r-self.target
            losses.append(float(np.mean(diff**2)))
            if gradient: image_grads.append(2*diff*r*(1-r)*o.slope*d/m.size)
        losses=np.array(losses)
        if o.risk:
            z=o.risk*(losses-losses.max()); weights=np.exp(z-logsumexp(z)); cost=float(losses.max()+(logsumexp(z)-np.log(len(z)))/o.risk)
        else: weights=np.full(len(losses),1/len(losses)); cost=float(losses.mean())
        g=np.zeros_like(m)
        if gradient:
            for f,k in self.kernels.items():
                q=sum((w*d for c,w,d in zip(self.corners,weights,image_grads) if c.focus_nm==f),start=np.zeros_like(m))
                # For u=Lm, d|u|²=2 Re(conj(u)Ldm). Adjoint L*=F^-1 conj(H) F.
                adj=np.fft.ifft2(np.fft.fft2(self._pad(q)*fields[f],axes=(-2,-1))*k.conj(),axes=(-2,-1))
                g+=2*self._crop(adj.real.sum(axis=0))
        # Smooth nonperiodic anisotropic total variation and binarisation penalty.
        for axis in (0,1):
            delta=np.diff(m,axis=axis); norm=np.sqrt(delta**2+o.tv_epsilon**2)
            cost+=o.tv*float((norm-o.tv_epsilon).sum())/m.size
            if gradient:
                v=o.tv*delta/norm/m.size
                if axis==0: g[:-1]-=v; g[1:]+=v
                else: g[:,:-1]-=v; g[:,1:]+=v
        cost+=o.binary*float(np.mean(m*(1-m)))
        if gradient: g+=o.binary*(1-2*m)/m.size
        return cost,self.grid.reduce(g) if gradient else None
    def evaluate(self,params,*,etch_bias=0,acceptance=Acceptance()):
        mask=self.grid.binary(params); images=self.intensities(self.grid.initial(mask)); rows=[]
        for c in self.corners:
            printed=etch_proxy(develop(images[c.focus_nm],self.dose*c.dose_multiplier,self.optics),etch_bias)
            geom=metrics(self.target,printed); topo=topology(self.target,printed)
            rows.append(dict(focus_nm=c.focus_nm,dose_multiplier=c.dose_multiplier,geometry=geom,topology=topo,passed=acceptance.passes(geom,topo)))
        return dict(mean_iou=float(np.mean([r['geometry']['iou'] for r in rows])),worst_iou=min(r['geometry']['iou'] for r in rows),passing_corners=sum(r['passed'] for r in rows),corners=rows,mask_audit=mask_audit(mask,self.grid.tile))


def mask_audit(mask,tile=1):
    a=frozen_array(mask,binary=True); grid=MaskGrid(a.shape,tile)
    # Square morphological probes; not a full width/spacing rule checker.
    # Even-sized morphology is avoided by using an odd probe size for symmetric boundaries.
    n=tile if tile%2 else tile+1; footprint=np.ones((n,n),bool)
    opened=binary_opening(a,structure=footprint); closed=binary_closing(a,structure=footprint,border_value=1)
    perimeter=int(np.count_nonzero(np.diff(np.pad(a,1),axis=0))+np.count_nonzero(np.diff(np.pad(a,1),axis=1)))
    return dict(tile=tile,tile_aligned=bool(np.array_equal(grid.binary(grid.initial(a)),a)),fill_fraction=float(a.mean()),perimeter_pixel_edges=perimeter,probe_size_pixels=n,opening_removed_pixels=int(np.count_nonzero(a&~opened)),closing_added_pixels=int(np.count_nonzero(~a&closed)))


def optimise(problem,initial,method='adam',steps=100,learning_rate=.08):
    """Projected GD with backtracking or projected Adam; retain best soft iterate."""
    p=_unit(initial,problem.grid.parameter_shape); steps=integer(steps,'steps',1,10000); lr=finite(learning_rate,'learning_rate',True)
    if method not in ('gd','adam'): raise ValueError('Unknown method')
    a=np.zeros_like(p); b=a.copy(); best=p.copy(); best_value=float('inf'); history=[]; calls=0
    for i in range(steps+1):
        value,g=problem.value_grad(p); calls+=1; history.append(value)
        if value<best_value: best_value=value; best=p.copy()
        if i==steps: break
        if method=='adam':
            a=.9*a+.1*g; b=.999*b+.001*g*g
            p=np.clip(p-lr*(a/(1-.9**(i+1)))/(np.sqrt(b/(1-.999**(i+1)))+1e-8),0,1)
        else:
            # Scale by parameter count, so learning rate is comparable across grids.
            direction=g*p.size; step=lr
            for _ in range(20):
                candidate=np.clip(p-step*direction,0,1); v,_=problem.value_grad(candidate,gradient=False); calls+=1
                if v<=value+1e-14: p=candidate; break
                step*=.5
    return best,dict(method=method,history=history,best_objective=best_value,objective_calls=calls,gradient_calls=steps+1)


def bayesian_search(objective, bounds, *, budget=24, seed=42, pool_size=256):
    """Small continuous GP/EI baseline, fixed RBF kernel, seeded candidate pool.

    Objective is minimized. Inputs normalized to [0,1]. No hidden test access.
    """
    bounds=np.asarray(bounds,dtype=float); budget=integer(budget,'budget',3,500); pool_size=integer(pool_size,'pool_size',8,10000)
    if bounds.ndim!=2 or bounds.shape[1]!=2 or not bounds.size or not np.isfinite(bounds).all() or np.any(bounds[:,1]<=bounds[:,0]): raise ValueError('Invalid bounds')
    rng=np.random.default_rng(seed); dim=len(bounds); x=[]; y=[]; actual=[]
    def kernel(a,b): return np.exp(-np.sum((a[:,None,:]-b[None,:,:])**2,axis=-1)/(2*.25**2))
    for i in range(budget):
        if i<min(5,budget): p=np.full(dim,.5) if i==0 else rng.random(dim)
        else:
            X=np.array(x); Y=np.array(y); scale=max(Y.std(),1e-9); z=(Y-Y.mean())/scale
            cf=cho_factor(kernel(X,X)+np.eye(len(X))*1e-6); pool=rng.random((pool_size,dim)); cross=kernel(X,pool)
            mu=cross.T@cho_solve(cf,z); std=np.sqrt(np.maximum(1-np.sum(cross*cho_solve(cf,cross),axis=0),1e-12))
            improvement=z.min()-mu-.01; u=improvement/std
            ei=improvement*ndtr(u)+std*np.exp(-u*u/2)/np.sqrt(2*np.pi); p=pool[np.argmax(ei)]
        v=bounds[:,0]+p*(bounds[:,1]-bounds[:,0]); loss=finite(objective(v),'objective'); x.append(p); y.append(loss); actual.append(v.tolist())
    best=int(np.argmin(y)); return np.array(actual[best]),dict(method='gp-ei',parameters=actual,history=y,best_objective=y[best],objective_calls=budget,gradient_calls=0,seed=seed)


def biased_mask(target,grid,bias_pixels,softness=1.):
    """Low-dimensional signed-distance mask family for Bayesian baseline."""
    t=frozen_array(target,binary=True); b=finite(bias_pixels,'bias'); s=finite(softness,'softness',True)
    dist=distance_transform_edt(t)-distance_transform_edt(~t)
    return grid.initial(expit((dist+b)/s))

@dataclass(frozen=True)
class BinaryRules:
    """Optional hard raster-proxy caps, in pixel units; no foundry DRC claim."""
    max_perimeter: int|None=None
    max_opening_removed: int|None=None
    max_closing_added: int|None=None
    def __post_init__(self):
        for name in ('max_perimeter','max_opening_removed','max_closing_added'):
            v=getattr(self,name)
            if v is not None: object.__setattr__(self,name,integer(v,name,0))
    def passes(self,audit):
        return bool(audit['tile_aligned'] and all(v is None or audit[k]<=v for v,k in [(self.max_perimeter,'perimeter_pixel_edges'),(self.max_opening_removed,'opening_removed_pixels'),(self.max_closing_added,'closing_added_pixels')]))


def polish_binary(problem,initial,*,rules=BinaryRules(),budget=80,candidates=8):
    """Gradient-ranked binary coordinate flips, accepting only exact loss decreases.

    The initial candidate must satisfy hard rules. Budget counts forward/gradient
    objective calls; infeasible flips are audited but not simulated.
    """
    budget=integer(budget,'budget',1,10000); candidates=integer(candidates,'candidates',1,10000)
    p=problem.grid.initial(problem.grid.binary(initial)); audit=mask_audit(problem.grid.binary(p),problem.grid.tile)
    if not rules.passes(audit): raise ValueError('Initial binary mask violates hard rules')
    value,g=problem.value_grad(p); calls=grad_calls=1; history=[value]; accepted=0; rejected=0
    while calls<budget:
        scores=(g*(1-2*p)).ravel(); improved=False
        for ix in np.argsort(scores,kind='stable')[:candidates]:
            q=p.copy(); q.flat[ix]=1-q.flat[ix]
            if not rules.passes(mask_audit(problem.grid.binary(q),problem.grid.tile)):
                rejected+=1; continue
            v,_=problem.value_grad(q,gradient=False); calls+=1
            if v<value-1e-12:
                p=q; value=v; history.append(v); accepted+=1; improved=True; break
            if calls>=budget: break
        if not improved or calls>=budget: break
        value,g=problem.value_grad(p); calls+=1; grad_calls+=1
    return p,dict(method='constrained-binary-flips',history=history,best_objective=value,objective_calls=calls,gradient_calls=grad_calls,accepted_flips=accepted,infeasible_flips=rejected,rules={'max_perimeter':rules.max_perimeter,'max_opening_removed':rules.max_opening_removed,'max_closing_added':rules.max_closing_added})


@dataclass(frozen=True,eq=False)
class CorrectedMaskBackend:
    """Opt-in immutable photomask distinct from the desired Scenario.target."""
    mask: np.ndarray
    settings: ImagingConfig=ImagingConfig()
    def __post_init__(self):
        if not isinstance(self.settings,ImagingConfig): raise TypeError('Invalid settings')
        object.__setattr__(self,'mask',frozen_array(_unit(self.mask),binary=True))
    @property
    def model_id(self): return 'f1-corrected-binary-mask-abbe-v1'
    def image(self,scenario,config):
        from .optics import abbe
        if self.mask.shape!=scenario.target.shape: raise ValueError('Mask/target shape mismatch')
        return abbe(self.mask,scenario.disturbance.focus_nm,config.optics,self.settings)
    def develop(self,intensity,dose,config): return develop(intensity,dose,config.optics)
    def etch(self,opening,bias_px,config): return etch_proxy(opening,bias_px)
    def provenance(self):
        from dataclasses import asdict
        import hashlib
        return dict(settings=asdict(self.settings),mask_shape=list(self.mask.shape),mask_sha256=hashlib.sha256(self.mask.tobytes()).hexdigest())
