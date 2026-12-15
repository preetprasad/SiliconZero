"""Sample-average inverse lithography with conditional Poisson resist probabilities.
All physics uncalibrated. Fixed field ensemble; no differentiation through random draws.
"""
from dataclasses import asdict
import numpy as np
from scipy.special import gammainc, gammaln, expit, logsumexp, xlogy
from scipy.sparse import csr_matrix
from .contracts import ProcessConfig, Grid, frozen_array, integer, finite
from .continuous import Setpoints
from .inverse import MaskGrid, Objective, BinaryRules, mask_audit, optimise, polish_binary, _unit
from .optics import transfer_stack, abbe
from .stochastic import realize, NoiseConfig
from .stochastic_demo import SETTINGS
from .physics import Optics


def translation(shape,xy_nm,pitch,boundary='zero'):
    """Bilinear image shift matrix; transpose is the exact discrete adjoint."""
    h,w=shape; x,y=xy_nm; yy,xx=np.indices(shape); u=xx-x/pitch; v=yy-y/pitch
    ix=np.floor(u).astype(int); iy=np.floor(v).astype(int); a=u-ix; b=v-iy
    rows=[]; cols=[]; vals=[]
    for dx,dy,weight in [(0,0,(1-a)*(1-b)),(1,0,a*(1-b)),(0,1,(1-a)*b),(1,1,a*b)]:
        q=ix+dx; p=iy+dy
        if boundary=='periodic': valid=np.ones(shape,bool); q=q%w; p=p%h
        elif boundary=='zero': valid=(q>=0)&(q<w)&(p>=0)&(p<h)
        else: raise ValueError('Unknown boundary')
        rows.extend(np.flatnonzero(valid)); cols.extend((p*w+q)[valid]); vals.extend(weight[valid])
    return csr_matrix((vals,(rows,cols)),shape=(h*w,h*w))


def print_probability(exposure,threshold,photons,slope=18.):
    """Return P(N>=ceil(P*T)) and derivative w.r.t. exposure, or quiet sigmoid.
    For positive thresholds the derivative is P*Pr(N=k-1). The quiet sigmoid is a surrogate.
    """
    if photons is None:
        p=expit(slope*(exposure-threshold)); return p,slope*p*(1-p)
    # np.ceil may disagree with floating division at a representable exact boundary;
    # adjust to the smallest integer satisfying the simulator's actual comparison.
    k=np.maximum(1,np.ceil(photons*threshold)).astype(np.int64)
    k=np.where((k-1)/photons>=threshold,k-1,k); k=np.where(k/photons<threshold,k+1,k)
    lam=photons*np.maximum(exposure,0.)
    p=gammainc(k,lam)
    derivative=photons*np.exp(xlogy(k-1,lam)-lam-gammaln(k))
    return p,derivative


class StochasticInverse:
    def __init__(self,target,grid,realizations,control=Setpoints(),config=ProcessConfig(),settings=SETTINGS,objective=Objective(risk=10.,binary=.02)):
        self.target=frozen_array(target,binary=True); self.grid=grid; self.config=config; self.settings=settings; self.objective=objective; self.control=control
        self.realizations=tuple(realizations)
        if not self.realizations or len(self.realizations)>64 or grid.shape!=config.grid.shape or self.target.shape!=grid.shape or not self.target.any(): raise ValueError('Invalid ensemble/geometry')
        if any(r.grid!=config.grid for r in self.realizations): raise ValueError('Ensemble grid mismatch')
        self.pad=settings.pad_pixels; self.kernels=[]; self.shifts=[]
        for r in self.realizations:
            self.kernels.append(transfer_stack(grid.shape,config.optics,settings,r.disturbance.focus_nm+control.focus_nm))
            self.shifts.append(translation(grid.shape,(r.overlay_xy_nm[0]+control.x_nm,r.overlay_xy_nm[1]+control.y_nm),config.grid.pixel_nm,r.noise.overlay_boundary))
        self.calls=0; self.gradient_calls=0
    def _pad(self,a): return np.pad(a,self.pad) if self.pad else a
    def _crop(self,a): return a[self.pad:-self.pad,self.pad:-self.pad] if self.pad else a
    def value_grad(self,params,*,gradient=True):
        self.calls+=1; self.gradient_calls+=int(gradient)
        p=_unit(params,self.grid.parameter_shape); m=self.grid.expand(p); spectrum=np.fft.fft2(self._pad(m)); o=self.objective
        losses=[]; grads=[]; sign=1-2*self.target.astype(float)
        for r,k,s in zip(self.realizations,self.kernels,self.shifts):
            u=np.fft.ifft2(spectrum*k,axes=(-2,-1)); intensity=self._crop(np.sum(abs(u)**2,axis=0)); factor=self.control.dose*r.disturbance.dose_multiplier*r.dose_field
            exposure=(s@intensity.ravel()).reshape(m.shape)*factor
            prob,deriv=print_probability(exposure,self.config.optics.resist_threshold*r.threshold_field,r.noise.photons_per_unit,o.slope)
            losses.append(float(np.mean(self.target+sign*prob)))
            if gradient:
                q=(s.T@(sign*deriv*factor/m.size).ravel()).reshape(m.shape)
                adj=np.fft.ifft2(np.fft.fft2(self._pad(q)*u,axes=(-2,-1))*k.conj(),axes=(-2,-1))
                grads.append(2*self._crop(adj.real.sum(axis=0)))
        losses=np.asarray(losses)
        if o.risk:
            z=o.risk*(losses-losses.max()); weights=np.exp(z-logsumexp(z)); cost=float(losses.max()+(logsumexp(z)-np.log(len(z)))/o.risk)
        else: weights=np.full(len(losses),1/len(losses)); cost=float(losses.mean())
        g=sum((w*v for w,v in zip(weights,grads)),start=np.zeros_like(m))
        for axis in (0,1):
            delta=np.diff(m,axis=axis); norm=np.sqrt(delta**2+o.tv_epsilon**2); cost+=o.tv*float((norm-o.tv_epsilon).sum())/m.size
            if gradient:
                v=o.tv*delta/norm/m.size
                if axis==0: g[:-1]-=v; g[1:]+=v
                else: g[:,:-1]-=v; g[:,1:]+=v
        cost+=o.binary*float(np.mean(m*(1-m)))
        if gradient: g+=o.binary*(1-2*m)/m.size
        return cost,self.grid.reduce(g) if gradient else None


def ensemble(config,seed,n=6,noise=None):
    from .stochastic_demo import MILD,STRESS
    n=integer(n,'ensemble size',1,64); seed=integer(seed,'seed',0)
    return tuple(realize(config.grid,noise if noise is not None else (MILD if i%2==0 else STRESS),seed+i) for i in range(n))


def fit_mask(target,mask,realizations,*,config=ProcessConfig(),steps=20,polish_budget=20,joint=True):
    """Alternate mask relaxation, finite control search, hard-constrained binary refinement.
    Selection uses only the supplied optimisation ensemble. Etch remains neutral during fitting.
    """
    grid=MaskGrid(target.shape,2); initial=grid.initial(mask); binary=grid.binary(initial)
    perimeter=mask_audit(binary,grid.tile)['perimeter_pixel_edges']; rules=BinaryRules(max_perimeter=max(1,int(2*perimeter)))
    control=Setpoints(); problem=StochasticInverse(target,grid,realizations,control,config)
    start=grid.initial(binary); start_loss=problem.value_grad(start,gradient=False)[0]
    p,trace=optimise(problem,start.clip(.02,.98),steps=steps,learning_rate=.07)
    q=grid.initial(grid.binary(p)); candidates=[(start_loss,start)]
    if rules.passes(mask_audit(grid.binary(q),grid.tile)): candidates.append((problem.value_grad(q,gradient=False)[0],q))
    value,p=min(candidates,key=lambda a:a[0]); base_calls=problem.calls; base_grads=problem.gradient_calls
    searched=[]; extra_calls=0; extra_grads=0
    if joint:
        # Bounded coordinate search; setpoints are shared across all training disturbances.
        bounds={'dose':(.65,1.6),'focus_nm':(-120.,120.),'x_nm':(-20.,20.),'y_nm':(-20.,20.)}
        for scale in (1.,.5):
            for key,step in [('dose',.15),('focus_nm',60.),('x_nm',10.),('y_nm',10.)]:
                origin=getattr(control,key)
                for direction in (-1,1):
                    proposed=float(np.clip(origin+direction*step*scale,*bounds[key]))
                    c=Setpoints(**(asdict(control)|{key:proposed}))
                    if c==control: continue
                    other=StochasticInverse(target,grid,realizations,c,config)
                    v,_=other.value_grad(p,gradient=False); extra_calls+=1; searched.append(dict(control=asdict(c),loss=v))
                    if v<value: control=c; value=v; problem=other
        # Refine mask again at selected control, then compare projected binary iterate.
        q,tr2=optimise(problem,p.clip(.02,.98),steps=max(1,steps//2),learning_rate=.05)
        q=grid.initial(grid.binary(q)); v,_=problem.value_grad(q,gradient=False)
        if v<value and rules.passes(mask_audit(grid.binary(q),grid.tile)): p=q; value=v
        extra_calls+=tr2['objective_calls']+1; extra_grads+=tr2['gradient_calls']
    p,polish=polish_binary(problem,p,rules=rules,budget=polish_budget,candidates=8)
    return grid.binary(p),control,dict(start_loss=start_loss,final_loss=polish['best_objective'],relaxation=trace,polish=polish,control_search=searched,objective_calls=base_calls+extra_calls+polish['objective_calls'],gradient_calls=base_grads+extra_grads+polish['gradient_calls'],ensemble_size=len(realizations),mask_audit=mask_audit(grid.binary(p),grid.tile),perimeter_limit=rules.max_perimeter)


def convergence():
    """Same continuous polygon and physical field of view, fractional-coverage amplitude.
    Compare block-averaged intensities against the 5 nm reference; no stochastic rescaling.
    """
    from .geometry import Polygon,LayerKey,LayerSpec,Window,rasterize
    key=LayerKey(1); poly=Polygon(key,((113,147),(477,147),(477,323),(319,323),(319,801),(113,801)))
    arrays={}; rows=[]
    for pitch in (20,10,5):
        g=Grid(1280//pitch,1280//pitch,pitch); layer=rasterize([poly],Window(g),{key:LayerSpec('test','mask')},mode='area')['test']
        intensity=abbe(layer.coverage,80,Optics(pixel_nm=pitch),SETTINGS); arrays[pitch]=(layer.coverage,intensity)
        rows.append(dict(pitch_nm=pitch,vector_area_nm2=layer.vector_area_nm2,coverage_area_nm2=float(layer.coverage.sum()*pitch**2),binary_area_nm2=float(layer.mask.sum()*pitch**2)))
    fine=arrays[5][1]
    for row in rows:
        p=row['pitch_nm']; k=p//5; ref=fine.reshape(1280//p,k,1280//p,k).mean(axis=(1,3)); a=arrays[p][1]
        row['relative_intensity_l2']=float(np.linalg.norm(a-ref)/np.linalg.norm(ref))
        row['binary_area_error_nm2']=abs(row['binary_area_nm2']-row['vector_area_nm2'])
    return rows
