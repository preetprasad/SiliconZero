"""Dependency-light typed process engine; legacy experiment remains available."""
from dataclasses import dataclass, replace
import numpy as np
from . import physics
from .contracts import (Grid, ProcessConfig, Scenario, Disturbance, Stage, WaferState,
    Observation, ExposureAction, EtchAction, PhysicsBackend, AREA_BINS, integer)
from .sampling import sample_components

class ReferenceBackend:
    model_id = 'f0-coherent-threshold-morphology-v1'
    def image(self, scenario, config):
        return physics.aerial(scenario.target, scenario.disturbance.focus_nm, config.optics)
    def develop(self, intensity, dose, config):
        return physics.develop(intensity, dose, config.optics)
    def etch(self, opening, bias_px, config):
        return physics.etch_proxy(opening, bias_px)


def synthetic_scenario(seed: int, grid: Grid = Grid()) -> Scenario:
    seed = integer(seed, 'seed', 0)
    if grid.shape != (64,64): raise ValueError('Legacy synthetic generator requires 64x64; supply a custom Scenario for other shapes')
    family, target, focus, drift = sample_components(seed)
    return Scenario(grid, family, target, Disturbance(focus, drift), seed)

@dataclass(frozen=True)
class Transition:
    observation: Observation
    reward: float
    terminated: bool
    truncated: bool = False

class ProcessEngine:
    def __init__(self, config: ProcessConfig = ProcessConfig(), backend: PhysicsBackend | None = None):
        if not isinstance(config, ProcessConfig): raise TypeError('Expected ProcessConfig')
        self.config = config
        self.backend = ReferenceBackend() if backend is None else backend
        self._state = None
    @property
    def state(self) -> WaferState:
        """Privileged research access. Do not pass this to an agent."""
        if self._state is None: raise RuntimeError('Reset required')
        return self._state
    def reset(self, scenario: Scenario) -> Observation:
        if not isinstance(scenario, Scenario) or scenario.grid != self.config.grid: raise ValueError('Scenario/config grid mismatch')
        self._state = WaferState(scenario, self.backend.image(scenario,self.config))
        return self.observe()
    def observe(self) -> Observation:
        s = self.state
        if s.stage == Stage.EXPOSURE: return Observation(s.stage,s.scenario.family)
        ratio = s.opening.sum() / s.scenario.target.sum()
        return Observation(s.stage,s.scenario.family,s.exposure.index,int(np.digitize(ratio, AREA_BINS)))
    def step(self, action: ExposureAction | EtchAction) -> Transition:
        s = self.state
        if s.stage == Stage.COMPLETE: raise RuntimeError('Episode already terminal')
        if s.stage == Stage.EXPOSURE:
            if not isinstance(action,ExposureAction): raise ValueError('ExposureAction required')
            opening = self.backend.develop(s.intensity,action.relative_dose*s.scenario.disturbance.dose_multiplier,self.config)
            self._state = replace(s,stage=Stage.ETCH,exposure=action,opening=opening)
            return Transition(self.observe(),0.,False)
        if not isinstance(action,EtchAction): raise ValueError('EtchAction required')
        final = self.backend.etch(s.opening,action.bias_px,self.config)
        new_state = replace(s,stage=Stage.COMPLETE,etch=action,final=final)
        reward = physics.metrics(s.scenario.target,new_state.final)['iou']
        self._state = new_state
        return Transition(self.observe(),reward,True)
