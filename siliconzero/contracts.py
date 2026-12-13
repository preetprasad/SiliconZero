"""Versioned, unit-explicit contracts for the F0 two-stage process.

Array coordinates are [row=y, column=x]; pixel centers, square grid.
No physical thickness, electrical connectivity or calibrated process data.
"""
from dataclasses import dataclass, field
from enum import IntEnum
from numbers import Integral, Real
from typing import Protocol
import numpy as np
from numpy.typing import NDArray
from .physics import Optics

SCHEMA_VERSION = "1.0"
DOSES = (0.65, 0.85, 1.05, 1.30, 1.60)
BIASES = (-1, 0, 1)
AREA_BINS = (.65, .85, .95, 1.05, 1.15, 1.35)

class Stage(IntEnum):
    EXPOSURE = 0
    ETCH = 1
    COMPLETE = 2


def integer(value, name, lower, upper=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < lower or (upper is not None and value > upper):
        raise ValueError(f"{name} must be an integer in [{lower}, {upper if upper is not None else 'inf'}]")
    return int(value)


def finite(value, name, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"Invalid {name}")
    return float(value)


def frozen_array(value, *, binary=False):
    a = np.asarray(value)
    if a.ndim != 2 or not a.size or a.dtype.kind not in 'buif' or not np.isfinite(a).all():
        raise ValueError("Expected nonempty finite real 2-D grid")
    if binary and not np.all((a == 0) | (a == 1)):
        raise ValueError("Expected binary grid")
    if not binary and np.any(a < 0):
        raise ValueError("Expected nonnegative grid")
    b = np.ascontiguousarray(a, dtype=np.bool_ if binary else np.float64)
    # Immutable bytes backing: neither input nor output aliases mutable state.
    return np.frombuffer(b.tobytes(), dtype=b.dtype).reshape(b.shape)

@dataclass(frozen=True)
class Grid:
    rows: int = 64
    cols: int = 64
    pixel_nm: float = 20.0
    def __post_init__(self):
        object.__setattr__(self, 'rows', integer(self.rows, 'rows', 1))
        object.__setattr__(self, 'cols', integer(self.cols, 'cols', 1))
        object.__setattr__(self, 'pixel_nm', finite(self.pixel_nm, 'pixel_nm', True))
    @property
    def shape(self): return (self.rows, self.cols)

@dataclass(frozen=True)
class ProcessConfig:
    grid: Grid = field(default_factory=Grid)
    optics: Optics = field(default_factory=Optics)
    def __post_init__(self):
        if not isinstance(self.grid, Grid) or not isinstance(self.optics, Optics):
            raise TypeError('Expected Grid and Optics')
        if self.grid.pixel_nm != self.optics.pixel_nm:
            raise ValueError('Grid and optics pixel sizes must match')

@dataclass(frozen=True)
class Disturbance:
    focus_nm: float
    dose_multiplier: float
    def __post_init__(self):
        object.__setattr__(self, 'focus_nm', finite(self.focus_nm, 'focus_nm'))
        object.__setattr__(self, 'dose_multiplier', finite(self.dose_multiplier, 'dose_multiplier', True))

@dataclass(frozen=True, eq=False)
class Scenario:
    grid: Grid
    family: int
    target: NDArray[np.bool_]
    disturbance: Disturbance
    seed: int | None = None
    def __post_init__(self):
        if not isinstance(self.grid, Grid) or not isinstance(self.disturbance, Disturbance):
            raise TypeError('Expected Grid and Disturbance')
        object.__setattr__(self, 'family', integer(self.family, 'family', 0, 2))
        if self.seed is not None: object.__setattr__(self, 'seed', integer(self.seed, 'seed', 0))
        a = frozen_array(self.target, binary=True)
        if a.shape != self.grid.shape or not a.any(): raise ValueError('Target must match grid and be nonempty')
        object.__setattr__(self, 'target', a)

@dataclass(frozen=True)
class ExposureAction:
    index: int
    def __post_init__(self): object.__setattr__(self, 'index', integer(self.index, 'dose index', 0, len(DOSES)-1))
    @property
    def relative_dose(self): return DOSES[self.index]

@dataclass(frozen=True)
class EtchAction:
    index: int
    def __post_init__(self): object.__setattr__(self, 'index', integer(self.index, 'etch index', 0, len(BIASES)-1))
    @property
    def bias_px(self): return BIASES[self.index]

@dataclass(frozen=True)
class Observation:
    stage: Stage
    family: int
    exposure_index: int | None = None
    area_bin: int | None = None
    def __post_init__(self):
        if not isinstance(self.stage, Stage): raise TypeError('Expected Stage')
        object.__setattr__(self, 'family', integer(self.family, 'family', 0, 2))
        if self.stage == Stage.EXPOSURE:
            if self.exposure_index is not None or self.area_bin is not None: raise ValueError('Premature metrology')
        else:
            object.__setattr__(self, 'exposure_index', integer(self.exposure_index, 'dose index', 0, 4))
            object.__setattr__(self, 'area_bin', integer(self.area_bin, 'area bin', 0, 6))
    def encode(self):
        return np.array([int(self.stage), self.family, 5 if self.exposure_index is None else self.exposure_index, 7 if self.area_bin is None else self.area_bin], dtype=np.int64)

@dataclass(frozen=True, eq=False)
class WaferState:
    """Private simulator state, not the policy observation."""
    scenario: Scenario
    intensity: NDArray[np.float64]
    stage: Stage = Stage.EXPOSURE
    exposure: ExposureAction | None = None
    opening: NDArray[np.bool_] | None = None
    etch: EtchAction | None = None
    final: NDArray[np.bool_] | None = None
    def __post_init__(self):
        if not isinstance(self.scenario, Scenario) or not isinstance(self.stage, Stage): raise TypeError('Invalid scenario/stage')
        expected = {Stage.EXPOSURE:(False,False), Stage.ETCH:(True,False), Stage.COMPLETE:(True,True)}[self.stage]
        if (isinstance(self.exposure, ExposureAction), isinstance(self.etch, EtchAction)) != expected or (self.opening is not None, self.final is not None) != expected or (not expected[0] and self.exposure is not None) or (not expected[1] and self.etch is not None):
            raise ValueError('State fields inconsistent with process stage')
        for name in ('intensity','opening','final'):
            v = getattr(self,name)
            if v is not None:
                a = frozen_array(v, binary=name != 'intensity')
                if a.shape != self.scenario.grid.shape: raise ValueError('State grid mismatch')
                object.__setattr__(self,name,a)

class PhysicsBackend(Protocol):
    model_id: str
    def image(self, scenario: Scenario, config: ProcessConfig) -> NDArray[np.float64]: ...
    def develop(self, intensity: NDArray[np.float64], dose: float, config: ProcessConfig) -> NDArray[np.bool_]: ...
    def etch(self, opening: NDArray[np.bool_], bias_px: int, config: ProcessConfig) -> NDArray[np.bool_]: ...
