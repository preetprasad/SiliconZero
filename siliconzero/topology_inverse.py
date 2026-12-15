"""Resolution-aware, topology-sensitive inverse lithography (uncalibrated scalar model).
Local core and bond losses are differentiable proxies, not exact topology guarantees.
"""
from dataclasses import replace
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion, binary_dilation
from scipy.special import logsumexp
from .contracts import Grid, ProcessConfig, BIASES, integer, finite
from .physics import Optics, metrics
from .verification import topology, Acceptance
from .continuous import Trial, Setpoints
from .stochastic_inverse import StochasticInverse, print_probability, ensemble
from .inverse import MaskGrid, Objective, optimise, mask_audit, _unit
from .stochastic_demo import SETTINGS, MILD, STRESS


def scaled_noise(noise,pitch_nm,reference_nm=20.):
    """Effective count density held constant; independent counts per pixel area."""
    p=finite(pitch_nm,'pitch',True); ref=finite(reference_nm,'reference pitch',True)
    return replace(noise,photons_per_unit=None if noise.photons_per_unit is None else noise.photons_per_unit*(p/ref)**2)


def config_at(pitch):
    if pitch not in (5,10,20): raise ValueError('Supported pitches: 5, 10, 20 nm')
    return ProcessConfig(Grid(1280//pitch,1280//pitch,pitch),Optics(pixel_nm=pitch))


def settings_at(pitch):
    return replace(SETTINGS,pad_pixels=SETTINGS.pad_pixels*20//pitch)


def upsample(a,k):
    k=integer(k,'scale',1,4); return np.asarray(a).repeat(k,0).repeat(k,1)


def connectivity_loss(p,target,pitch,weight=1.):
    """Weighted expected core/background mismatch + conditional adjacent bond errors.
    A foreground bond should print both endpoints; a background bond neither;
    at target boundaries use ordinary pixel loss. Independence conditional on fields.
    Returns scalar and exact derivative wrt pixel probabilities.
    """
    p=np.asarray(p,float); t=np.asarray(target,bool)
    if p.shape!=t.shape or p.ndim!=2 or not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError('Invalid probabilities')
    w=finite(weight,'weight'); pitch=finite(pitch,'pitch',True)
    if w<0: raise ValueError('Negative weight')
    sign=1-2*t.astype(float); mismatch=t+sign*p
    # Emphasise target interiors and nearby background separation; physical distances.
    core=distance_transform_edt(t)*pitch>=40
    guard=(~t)&(distance_transform_edt(~t)*pitch<=40)
    importance=1+w*(core|guard); norm=importance.sum()
    value=float(np.sum(importance*mismatch)/norm); grad=importance*sign/norm
    for axis in (0,1):
        a,b=(np.s_[:-1,:],np.s_[1:,:]) if axis==0 else (np.s_[:,:-1],np.s_[:,1:])
        same=t[a]==t[b]; n=max(1,int(same.sum())); left=np.where(t[a],p[a],1-p[a]); right=np.where(t[b],p[b],1-p[b]); scale=w*.25/n
        value+=scale*float(np.sum((1-left*right)*same)); grad[a]-=scale*same*right*np.where(t[a],1.,-1.); grad[b]-=scale*same*left*np.where(t[b],1.,-1.)
    return value,grad


class TopologyInverse(StochasticInverse):
    def __init__(self,*args,weight=1.,**kwargs):
        super().__init__(*args,**kwargs); self.weight=weight
    def value_grad(self,params,*,gradient=True):
        self.calls+=1; self.gradient_calls+=int(gradient)
        p=_unit(params,self.grid.parameter_shape); m=self.grid.expand(p); spectrum=np.fft.fft2(self._pad(m)); o=self.objective
        losses=[]; grads=[]
        for r,k,s in zip(self.realizations,self.kernels,self.shifts):
            u=np.fft.ifft2(spectrum*k,axes=(-2,-1)); intensity=self._crop(np.sum(abs(u)**2,axis=0)); factor=self.control.dose*r.disturbance.dose_multiplier*r.dose_field
            exposure=(s@intensity.ravel()).reshape(m.shape)*factor
            prob,deriv=print_probability(exposure,self.config.optics.resist_threshold*r.threshold_field,r.noise.photons_per_unit,o.slope)
            loss,dp=connectivity_loss(prob,self.target,self.config.grid.pixel_nm,self.weight); losses.append(loss)
            if gradient:
                q=(s.T@(dp*deriv*factor).ravel()).reshape(m.shape)
                adj=np.fft.ifft2(np.fft.fft2(self._pad(q)*u,axes=(-2,-1))*k.conj(),axes=(-2,-1)); grads.append(2*self._crop(adj.real.sum(axis=0)))
        losses=np.asarray(losses)
        if o.risk:
            z=o.risk*(losses-losses.max()); weights=np.exp(z-logsumexp(z)); cost=float(losses.max()+(logsumexp(z)-np.log(len(z)))/o.risk)
        else: weights=np.full(len(losses),1/len(losses)); cost=float(losses.mean())
        g=sum((w*v for w,v in zip(weights,grads)),start=np.zeros_like(m))
        for axis in (0,1):
            delta=np.diff(m,axis=axis); norm=np.sqrt(delta**2+o.tv_epsilon**2); scale=o.tv*20./self.config.grid.pixel_nm; cost+=scale*float((norm-o.tv_epsilon).sum())/m.size
            if gradient:
                v=scale*delta/norm/m.size
                if axis==0: g[:-1]-=v; g[1:]+=v
                else: g[:,:-1]-=v; g[:,1:]+=v
        cost+=o.binary*float(np.mean(m*(1-m)))
        if gradient: g+=o.binary*(1-2*m)/m.size
        return cost,self.grid.reduce(g) if gradient else None


def cd_probes(target,pitch):
    """Sample horizontal/vertical target runs at physical 40 nm row intervals.
    Not a canonical SEM CD measurement; probes may include junctions and endcaps.
    """
    t=np.asarray(target,bool); stride=max(1,round(40/pitch)); probes=[]
    for axis,a in enumerate((t,t.T)):
        for row in range(stride//2,a.shape[0],stride):
            edges=np.flatnonzero(np.diff(np.r_[False,a[row],False].astype(int)))
            for lo,hi in edges.reshape(-1,2):
                if (hi-lo)*pitch>=40: probes.append((axis,row,int((lo+hi-1)//2),int(hi-lo)))
    if not probes: raise ValueError('No CD probes')
    return tuple(probes)


def cd_report(printed,probes,pitch,tolerance_nm=40.):
    """Width of printed contiguous run containing target probe center; absent=0."""
    a=np.asarray(printed,bool); errors=[]; absent=0
    for axis,row,center,width in probes:
        line=(a if axis==0 else a.T)[row]; n=0
        if line[center]:
            lo=center; hi=center+1
            while lo>0 and line[lo-1]: lo-=1
            while hi<len(line) and line[hi]: hi+=1
            n=hi-lo
        else: absent+=1
        errors.append(abs(n-width)*pitch)
    err=np.asarray(errors); fraction=float(np.mean(err<=tolerance_nm)); return dict(cd_mean_nm=float(err.mean()),cd_p95_nm=float(np.quantile(err,.95)),cd_within=fraction,cd_missing=absent,cd_pass=bool(fraction>=.9 and absent==0))


class PhysicalTrial(Trial):
    """New opt-in simulator: fixed count density, fixed physical Manhattan etch radius."""
    def __init__(self,target,mask,seed,noise,pitch=10):
        self.pitch=pitch; super().__init__(target,mask,seed,scaled_noise(noise,pitch),config_at(pitch),settings_at(pitch)); self.probes=cd_probes(target,pitch)
    def assess(self,control,etch_indices=(0,1,2),arrays=False):
        image,opening=self.expose(control); out=[]
        for e in etch_indices:
            e=integer(e,'etch',0,2); radius=20//self.pitch
            printed=binary_erosion(opening,iterations=radius) if e==0 else binary_dilation(opening,iterations=radius) if e==2 else opening.copy()
            g=metrics(self.target,printed); t=topology(self.target,printed); d=sum(t[k] for k in ('missing_components','split_components','merged_components','extraneous_components')); cd=cd_report(printed,self.probes,self.pitch); passed=Acceptance().passes(g,t)
            row=dict(etch=e,iou=g['iou'],defects=d,passed=passed,strict=bool(passed and cd['cd_pass']),**cd); self.recipes+=1
            if arrays: row['arrays']=dict(target=self.target,mask=self.mask,printed=printed,opening=opening,aerial=image)
            out.append(row)
        return out


def score(rows):
    return (sum(r['strict'] for r in rows),sum(r['passed'] for r in rows),sum(r['defects']==0 for r in rows),-sum(r['defects'] for r in rows),float(np.mean([r['cd_within'] for r in rows])),float(np.mean([r['iou'] for r in rows])))


def fit(target,initial,seed,method,steps=6,polish=6):
    """Fixed 40 nm binary tiles; coarse/fine stages preserve parameter identity.
    Hard refinement ranks flips by adjoint, selects on separate fit-time scenarios.
    """
    if method not in ('coarse-pixel','multires-pixel','multires-topology'): raise ValueError('Unknown method')
    p=MaskGrid((64,64),2).initial(initial); p=(p>=.5).astype(float); base=p.copy(); limit=2*mask_audit(MaskGrid((64,64),2).binary(base),2)['perimeter_pixel_edges']*20
    stages=[]; topo=method=='multires-topology'; final=None
    def valid(q): return mask_audit(MaskGrid((64,64),2).binary(q),2)['perimeter_pixel_edges']*20<=limit and q.any()
    for pitch in (20,20 if method=='coarse-pixel' else 10):
        cfg=config_at(pitch); grid=MaskGrid(cfg.grid.shape,40//pitch); t=upsample(target,20//pitch); rs=tuple(ensemble(cfg,seed+i,1,scaled_noise(MILD if i%2==0 else STRESS,pitch))[0] for i in range(4)); problem=TopologyInverse(t,grid,rs,config=cfg,settings=settings_at(pitch),weight=1. if topo else 0.)
        start=problem.value_grad(p,gradient=False)[0]; q,trace=optimise(problem,p.clip(.02,.98),steps=steps,learning_rate=.07); q=(q>=.5).astype(float); v=problem.value_grad(q,gradient=False)[0]
        if valid(q) and v<start: p=q
        stages.append(dict(pitch=pitch,start=start,projected=v,trace=trace,calls=problem.calls,gradients=problem.gradient_calls)); final=problem
    # All variants use the same acceptance-aware final selection, at 10 nm.
    grid=MaskGrid((128,128),4); t=upsample(target,2); controls=Setpoints(); selection=[(seed+100+i,MILD if i%2==0 else STRESS) for i in range(4)]
    def assess(q): return [r for s,n in selection for r in PhysicalTrial(t,grid.binary(q),s,n).assess(controls)]
    def choose(rows): return max(range(3),key=lambda e:score([r for r in rows if r['etch']==e]))
    rr=assess(p); etch=choose(rr); best=score([r for r in rr if r['etch']==etch]); initial_score=best; _,grad=final.value_grad(p); order=np.argsort((grad*(1-2*p)).ravel(),kind='stable'); accepted=0; evaluated=0
    for ix in order:
        if evaluated>=polish: break
        q=p.copy(); q.ravel()[ix]=1-q.ravel()[ix]
        if not valid(q): continue
        rows=assess(q); evaluated+=1; e=choose(rows); s=score([r for r in rows if r['etch']==e])
        # Hard non-degradation of sampled CD compliance; strict acceptance is preferred.
        if s>best and s[4]>=best[4]-1e-12: p=q; best=s; etch=e; accepted+=1
    return grid.binary(p),etch,dict(stages=stages,gradient_ranking_calls=1,polish_candidates=evaluated,polish_accepted=accepted,selection_recipes=12*(evaluated+1),initial_score=initial_score,final_score=best,perimeter_limit_nm=limit,perimeter_nm=mask_audit(grid.binary(p),4)['perimeter_pixel_edges']*10,fit_seeds=list(range(seed,seed+4)),selection_seeds=[s for s,n in selection])
