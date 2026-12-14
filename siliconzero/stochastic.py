"""Seeded, uncalibrated stochastic scalar lithography, independent of legacy backend.

All lengths in wafer-plane nm; dose/intensity relative, not photons per physical nm².
Independent named streams allow component ablation without shifting other streams.
"""
from dataclasses import dataclass, asdict
import hashlib
import numpy as np
from scipy.ndimage import gaussian_filter, shift
from .contracts import (finite, integer, frozen_array, Grid, ProcessConfig, Scenario,
                        Disturbance, Stage, Observation, AREA_BINS)
from .core import ProcessEngine
from .optics import ImagingConfig, abbe
from .physics import etch_proxy

STREAMS={'global':0,'dose_field':1,'threshold_field':2,'photons':3,'metrology':4,'overlay':5}

def stream(seed,name):
    return np.random.default_rng(np.random.SeedSequence(integer(seed,'seed',0),spawn_key=(STREAMS[name],)))

@dataclass(frozen=True)
class NoiseConfig:
    focus_sd_nm: float=0.
    dose_log_sd: float=0.
    overlay_sd_nm: float=0.
    spatial_dose_log_sd: float=0.
    dose_corr_nm: float=80.
    threshold_log_sd: float=0.
    threshold_corr_nm: float=40.
    photons_per_unit: float|None=None
    metrology_ratio_sd: float=0.
    overlay_boundary: str='zero'
    def __post_init__(self):
        for name in ('focus_sd_nm','dose_log_sd','overlay_sd_nm','spatial_dose_log_sd','threshold_log_sd','metrology_ratio_sd','dose_corr_nm','threshold_corr_nm'):
            v=finite(getattr(self,name),name)
            if v<0: raise ValueError(f'{name} must be nonnegative')
            object.__setattr__(self,name,v)
        if max(self.dose_log_sd,self.spatial_dose_log_sd,self.threshold_log_sd)>1: raise ValueError('Log-standard deviation >1 outside proxy domain')
        if self.photons_per_unit is not None:
            v=finite(self.photons_per_unit,'photons_per_unit',True)
            if not .01<=v<=1e8: raise ValueError('Effective photon scale outside numerical domain')
            object.__setattr__(self,'photons_per_unit',v)
        if self.overlay_boundary not in ('zero','periodic'): raise ValueError('Unknown overlay boundary')


def correlated_field(grid, corr_nm, rng):
    """Wrapped Gaussian smoothing of IID N(0,1), exact unit marginal variance.

    corr_nm is kernel sigma, not correlation-function length. No per-image
    centering/normalization (would distort ensemble statistics).
    """
    if not isinstance(grid,Grid) or grid.rows*grid.cols>1_000_000: raise ValueError('Unsupported field grid')
    sigma=finite(corr_nm,'correlation sigma')/grid.pixel_nm
    if not 0<=sigma<=256: raise ValueError('Correlation sigma outside numerical domain')
    white=rng.standard_normal(grid.shape)
    if sigma==0: return white
    impulse=np.zeros(grid.shape); impulse[0,0]=1
    kernel=gaussian_filter(impulse,sigma,mode='wrap')
    return gaussian_filter(white,sigma,mode='wrap')/np.linalg.norm(kernel)


def log_multiplier(z,sd):
    return np.exp(sd*z-.5*sd*sd)

@dataclass(frozen=True,eq=False)
class Realization:
    grid: Grid
    seed: int
    noise: NoiseConfig
    disturbance: Disturbance
    overlay_xy_nm: tuple[float,float]
    dose_field: np.ndarray
    threshold_field: np.ndarray
    metrology_error: float
    def __post_init__(self):
        if not isinstance(self.grid,Grid) or not isinstance(self.noise,NoiseConfig) or not isinstance(self.disturbance,Disturbance): raise TypeError('Invalid realization')
        object.__setattr__(self,'seed',integer(self.seed,'seed',0))
        xy=tuple(finite(x,'overlay coordinate') for x in self.overlay_xy_nm)
        if len(xy)!=2: raise ValueError('Expected x,y overlay')
        object.__setattr__(self,'overlay_xy_nm',xy)
        object.__setattr__(self,'metrology_error',finite(self.metrology_error,'metrology error'))
        for k in ('dose_field','threshold_field'):
            a=frozen_array(getattr(self,k))
            if a.shape!=self.grid.shape or np.any(a<=0): raise ValueError('Invalid positive field')
            object.__setattr__(self,k,a)
    def provenance(self):
        return dict(seed=self.seed,noise=asdict(self.noise),disturbance=asdict(self.disturbance),overlay_xy_nm=self.overlay_xy_nm,
                    metrology_error=self.metrology_error,streams=STREAMS.copy(),
                    dose_field_sha256=hashlib.sha256(self.dose_field.tobytes()).hexdigest(),
                    threshold_field_sha256=hashlib.sha256(self.threshold_field.tobytes()).hexdigest())


def realize(grid,noise=NoiseConfig(),seed=0):
    if not isinstance(noise,NoiseConfig) or not isinstance(grid,Grid) or grid.rows*grid.cols>1_000_000: raise ValueError('Invalid grid/noise')
    seed=integer(seed,'seed',0)
    focus,dose=stream(seed,'global').standard_normal(2)
    xy=stream(seed,'overlay').standard_normal(2)*noise.overlay_sd_nm
    def field(sd,corr,name):
        return log_multiplier(correlated_field(grid,corr,stream(seed,name)),sd) if sd else np.ones(grid.shape)
    return Realization(grid,seed,noise,Disturbance(focus*noise.focus_sd_nm,log_multiplier(dose,noise.dose_log_sd)),tuple(xy),
                       field(noise.spatial_dose_log_sd,noise.dose_corr_nm,'dose_field'),
                       field(noise.threshold_log_sd,noise.threshold_corr_nm,'threshold_field'),
                       float(stream(seed,'metrology').normal()*noise.metrology_ratio_sd))


def overlay_image(intensity,xy_nm,pixel_nm,boundary='zero'):
    a=frozen_array(intensity); pitch=finite(pixel_nm,'pixel_nm',True)
    x,y=(finite(v,'overlay') for v in xy_nm)
    if boundary not in ('zero','periodic'): raise ValueError('Unknown boundary')
    if x==0 and y==0: return a.copy()
    # Translate the aerial image relative to the fixed target, row=y column=x.
    return shift(a,(y/pitch,x/pitch),order=1,mode='grid-wrap' if boundary=='periodic' else 'grid-constant',cval=0.,prefilter=False)


def shot_exposure(exposure,photons_per_unit,rng):
    a=frozen_array(exposure)
    if photons_per_unit is None: return a.copy()
    p=finite(photons_per_unit,'photons_per_unit',True)
    lam=a*p
    if not np.isfinite(lam).all() or np.max(lam)>1e15: raise ValueError('Poisson rate outside numerical domain')
    return rng.poisson(lam)/p

@dataclass(frozen=True,eq=False)
class StochasticBackend:
    realization: Realization
    settings: ImagingConfig=ImagingConfig()
    mask: np.ndarray|None=None
    model_id='f1-scalar-stochastic-proxy-v1'
    def __post_init__(self):
        if not isinstance(self.realization,Realization) or not isinstance(self.settings,ImagingConfig): raise TypeError('Invalid backend')
        if self.mask is not None:
            m=frozen_array(self.mask,binary=True)
            if m.shape!=self.realization.grid.shape: raise ValueError('Mask shape mismatch')
            object.__setattr__(self,'mask',m)
    def image(self,scenario,config):
        r=self.realization
        if scenario.seed!=r.seed or scenario.grid!=r.grid or config.grid!=r.grid or scenario.disturbance!=r.disturbance: raise ValueError('Scenario does not match frozen trial')
        a=abbe(scenario.target if self.mask is None else self.mask,r.disturbance.focus_nm,config.optics,self.settings)
        return overlay_image(a,r.overlay_xy_nm,r.grid.pixel_nm,r.noise.overlay_boundary)
    def develop(self,intensity,dose,config):
        r=self.realization
        a=frozen_array(intensity)
        if a.shape!=r.grid.shape or config.grid!=r.grid: raise ValueError('Grid mismatch')
        exposure=a*finite(dose,'dose',True)*r.dose_field # engine already applies global dose
        sampled=shot_exposure(exposure,r.noise.photons_per_unit,stream(r.seed,'photons'))
        return sampled>=config.optics.resist_threshold*r.threshold_field
    def etch(self,opening,bias_px,config): return etch_proxy(opening,bias_px)
    def provenance(self):
        return dict(realization=self.realization.provenance(),settings=asdict(self.settings),
                    mask_sha256=None if self.mask is None else hashlib.sha256(self.mask.tobytes()).hexdigest(),
                    model_status='uncalibrated stochastic exposure/threshold/overlay proxies')

class StochasticProcessEngine(ProcessEngine):
    """Same transitions; agent observes noisy binned area only, not true state.

    A backend is bound to one realization. Construct a new engine for each trial;
    legacy process_window is not compatible with this fixed-realization backend.
    """
    def __init__(self,config,backend):
        if not isinstance(backend,StochasticBackend): raise TypeError('Expected stochastic backend')
        super().__init__(config,backend)
    def measured_area_ratio(self):
        s=self.state
        if s.opening is None: raise RuntimeError('No developed image')
        return max(0.,float(s.opening.sum()/s.scenario.target.sum()+self.backend.realization.metrology_error))
    def observe(self):
        s=self.state
        if s.stage==Stage.EXPOSURE: return Observation(s.stage,s.scenario.family)
        return Observation(s.stage,s.scenario.family,s.exposure.index,int(np.digitize(self.measured_area_ratio(),AREA_BINS)))


def make_engine(target,mask,config,settings,noise,seed,family=0):
    r=realize(config.grid,noise,seed)
    engine=StochasticProcessEngine(config,StochasticBackend(r,settings,mask))
    engine.reset(Scenario(config.grid,family,target,r.disturbance,r.seed))
    return engine


def straight_edge_roughness(mask,pixel_nm,*,edge='left',detrend=True):
    """Single straight vertical line ROI: per-row edge, RMS about fitted line.

    Rows lacking exactly one contiguous run are excluded and counted. No general
    layout LER or physical calibration; user must supply a suitable ROI.
    """
    a=frozen_array(mask,binary=True); pitch=finite(pixel_nm,'pixel_nm',True)
    if edge not in ('left','right') or not isinstance(detrend,bool): raise ValueError('Invalid edge options')
    y=[]; x=[]
    for i,row in enumerate(a):
        pos=np.flatnonzero(row)
        if len(pos) and pos[-1]-pos[0]+1==len(pos) and pos[0]>0 and pos[-1]<len(row)-1:
            y.append(i); x.append((pos[0] if edge=='left' else pos[-1]+1)*pitch)
    if len(x)<3: return dict(rows=len(x),excluded_rows=a.shape[0]-len(x),rms_nm=None,three_sigma_nm=None)
    x=np.array(x); fit=np.polyval(np.polyfit(y,x,1),y) if detrend else x.mean()
    rms=float(np.sqrt(np.mean((x-fit)**2)))
    return dict(rows=len(x),excluded_rows=a.shape[0]-len(x),rms_nm=rms,three_sigma_nm=3*rms)
