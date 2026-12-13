"""Independent geometric checks and deterministic process-window sweeps.

Connected components use 4-neighbour adjacency. These are raster proxies,
not electrical LVS/DRC, and do not detect every geometrical defect.
"""
from dataclasses import dataclass, asdict
from itertools import product
import numpy as np
from scipy.ndimage import label
from .contracts import (frozen_array, finite, Disturbance, Scenario,
                        ExposureAction, EtchAction)
from .core import ProcessEngine
from .physics import metrics


def topology(target, printed):
    t, p = frozen_array(target,binary=True), frozen_array(printed,binary=True)
    if t.shape != p.shape: raise ValueError('Shape mismatch')
    tl, nt = label(t); pl, np_ = label(p)
    pairs = np.unique(np.stack((tl[t&p],pl[t&p]),axis=1),axis=0)
    t_count = np.bincount(pairs[:,0],minlength=nt+1)[1:]
    p_count = np.bincount(pairs[:,1],minlength=np_+1)[1:]
    return dict(target_components=int(nt), printed_components=int(np_),
                missing_components=int(np.count_nonzero(t_count==0)),
                split_components=int(np.count_nonzero(t_count>1)),
                merged_components=int(np.count_nonzero(p_count>1)),
                extraneous_components=int(np.count_nonzero(p_count==0)))

@dataclass(frozen=True)
class Acceptance:
    min_iou: float = .90
    require_component_match: bool = True
    def __post_init__(self):
        v = finite(self.min_iou,'min_iou')
        if not 0 <= v <= 1: raise ValueError('min_iou outside [0,1]')
        if not isinstance(self.require_component_match,bool): raise TypeError('Expected bool')
        object.__setattr__(self,'min_iou',v)
    def passes(self, geometric, structural):
        return bool(geometric['iou'] >= self.min_iou and (not self.require_component_match or not any(structural[k] for k in ('missing_components','split_components','merged_components','extraneous_components'))))


def process_window(engine: ProcessEngine, scenario: Scenario, exposure: ExposureAction,
                   etch: EtchAction, focus_nm, dose_multipliers, acceptance=Acceptance()):
    """Cartesian sweep; every corner counted. No statistical yield interpretation."""
    focus = tuple(finite(x,'focus_nm') for x in focus_nm)
    dose = tuple(finite(x,'dose_multiplier',True) for x in dose_multipliers)
    if not focus or not dose or len(set(focus)) != len(focus) or len(set(dose)) != len(dose): raise ValueError('Axes must be nonempty with unique values')
    if not isinstance(exposure,ExposureAction) or not isinstance(etch,EtchAction): raise TypeError('Invalid recipe')
    # Preserve the caller's live episode by using an independent engine.
    probe = ProcessEngine(engine.config,engine.backend)
    corners=[]
    for f,d in product(focus,dose):
        probe.reset(Scenario(scenario.grid,scenario.family,scenario.target,Disturbance(f,d)))
        probe.step(exposure); probe.step(etch)
        g=metrics(scenario.target,probe.state.final); s=topology(scenario.target,probe.state.final)
        corners.append(dict(focus_nm=f,dose_multiplier=d,geometry=g,topology=s,passed=acceptance.passes(g,s)))
    return dict(acceptance=asdict(acceptance),recipe=dict(relative_dose=exposure.relative_dose,bias_px=etch.bias_px),
                corner_count=len(corners),passing_corners=sum(c['passed'] for c in corners),
                passing_fraction=sum(c['passed'] for c in corners)/len(corners),
                worst_iou=min(c['geometry']['iou'] for c in corners),corners=corners,
                caution='Deterministic grid coverage, not statistical yield or electrical verification.')
