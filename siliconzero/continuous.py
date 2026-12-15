"""Bounded continuous scanner setpoints for the inherited scalar stochastic model.
No calibrated tool ranges, continuous etching, or privileged controller implied.
"""
from dataclasses import dataclass, asdict
from itertools import product
import numpy as np
from scipy.stats import qmc
from .contracts import ProcessConfig, finite, integer, frozen_array, DOSES, BIASES
from .optics import abbe
from .stochastic import realize, overlay_image, shot_exposure, stream, NoiseConfig
from .stochastic_demo import SETTINGS
from .physics import metrics, etch_proxy
from .verification import topology, Acceptance

@dataclass(frozen=True)
class Setpoints:
    dose: float=1.6
    focus_nm: float=0.
    x_nm: float=0.
    y_nm: float=0.
    def __post_init__(self):
        for k,lo,hi in [('dose',.65,1.6),('focus_nm',-120,120),('x_nm',-20,20),('y_nm',-20,20)]:
            v=finite(getattr(self,k),k)
            if not lo<=v<=hi: raise ValueError(f'{k} outside experimental bounds')
            object.__setattr__(self,k,v)

class Trial:
    """One frozen noise realization; evaluate independent hypothetical exposures.
    Same seed streams, rate-dependent Poisson draws; not repeated physical exposures.
    """
    def __init__(self,target,mask,seed=0,noise=NoiseConfig(),config=ProcessConfig(),settings=SETTINGS):
        self.target=frozen_array(target,binary=True); self.mask=frozen_array(mask,binary=True)
        if self.target.shape!=config.grid.shape or self.mask.shape!=config.grid.shape or not self.target.any(): raise ValueError('Invalid geometry')
        self.config=config; self.settings=settings; self.r=realize(config.grid,noise,seed)
        self._cache={}; self.exposures=0; self.recipes=0
    def expose(self,control):
        if not isinstance(control,Setpoints): raise TypeError('Expected Setpoints')
        r=self.r; c=self.config; focus=r.disturbance.focus_nm+control.focus_nm
        # Cache the identical FFT computation across dose sweeps, not photon draws.
        if focus not in self._cache:
            if len(self._cache)>=128: self._cache.clear()
            self._cache[focus]=abbe(self.mask,focus,c.optics,self.settings)
        xy=(r.overlay_xy_nm[0]+control.x_nm,r.overlay_xy_nm[1]+control.y_nm)
        image=overlay_image(self._cache[focus],xy,c.grid.pixel_nm,r.noise.overlay_boundary)
        exposure=image*(control.dose*r.disturbance.dose_multiplier)*r.dose_field
        sampled=shot_exposure(exposure,r.noise.photons_per_unit,stream(r.seed,'photons'))
        opening=sampled>=c.optics.resist_threshold*r.threshold_field
        self.exposures+=1
        return image,opening
    def assess(self,control,etch_indices=(0,1,2),arrays=False):
        image,opening=self.expose(control); out=[]
        for e in etch_indices:
            e=integer(e,'etch index',0,2); printed=etch_proxy(opening,BIASES[e]); g=metrics(self.target,printed); t=topology(self.target,printed)
            d=sum(t[k] for k in ('missing_components','split_components','merged_components','extraneous_components'))
            row=dict(control=asdict(control),etch=e,iou=g['iou'],defects=d,passed=Acceptance().passes(g,t),mismatch_pixels=g['mismatch_pixels']); self.recipes+=1
            if arrays: row['arrays']=dict(target=self.target,mask=self.mask,aerial=image,opening=opening,printed=printed)
            out.append(row)
        return out


def candidates(power=4,seed=1001):
    """Nested finite diagnostic: legacy, dose-only sweep, then Sobol setpoints."""
    power=integer(power,'Sobol exponent',1,8)
    legacy=[Setpoints(d) for d in DOSES]
    dose=legacy+[Setpoints(float(d)) for d in np.linspace(.65,1.6,9) if not any(np.isclose(d,x.dose) for x in legacy)]
    points=qmc.Sobol(4,scramble=True,seed=seed).random_base2(power)
    joint=dose+[Setpoints(*p) for p in qmc.scale(points,[.65,-120,-20,-20],[1.6,120,20,20])]
    return legacy,dose,joint


def select(rows,criterion='iou'):
    if criterion=='iou': return max(rows,key=lambda r:(r['iou'],-r['defects']))
    if criterion=='acceptance': return max(rows,key=lambda r:(r['passed'],r['defects']==0,r['iou'],-r['defects']))
    if criterion=='utility': return max(rows,key=lambda r:r['iou']-.18*(r['defects']>0)+.2*r['passed'])
    raise ValueError('Unknown selection criterion')


def scan(trial,controls):
    return [r for c in controls for r in trial.assess(c)]
