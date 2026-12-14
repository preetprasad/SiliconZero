# SiliconZero — MVP 0.4 (package 0.4.0)

Cumulative research release from 0.3.0. Adds differentiable inverse lithography, exact discrete adjoint gradients, projected GD and Adam, Gaussian-process expected-improvement search, tile-grid mask constraints, and binary refinement. Uncalibrated scalar thin-mask optics and educational resist/etch proxies; not an industrial manufacturing recipe.

## Quick start

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,gym,interoperability]'
python -m pytest -q -rs
OPENBLAS_NUM_THREADS=1 python -m siliconzero.inverse_demo
```

Install `.[test]` alone if optional packages are unavailable. Gymnasium and gdstk integration tests were skipped locally; CI requires the real dependencies.

## Inverse lithography API

```python
from siliconzero.core import synthetic_scenario, ProcessEngine
from siliconzero.contracts import Disturbance, ExposureAction, EtchAction
from siliconzero.optics import ImagingConfig, Illumination
from siliconzero.inverse import MaskGrid, Objective, InverseProblem, optimise, CorrectedMaskBackend

scenario = synthetic_scenario(42)
grid = MaskGrid(scenario.target.shape, tile=2)
settings = ImagingConfig(Illumination.poles(.7, 4, 45))
problem = InverseProblem(scenario.target, grid, settings,
    corners=tuple(Disturbance(f,d) for f in (-120,0,120) for d in (.85,1.,1.15)),
    dose=1.6, objective=Objective(risk=15))
params, trace = optimise(problem, grid.initial(scenario.target).clip(.05,.95), method='adam', steps=100, learning_rate=.06)
mask = grid.binary(params)
print(problem.evaluate(params))
engine = ProcessEngine(backend=CorrectedMaskBackend(mask, settings))
engine.reset(scenario)
engine.step(ExposureAction(4))  # 1.6 relative dose
result = engine.step(EtchAction(1))  # zero etch bias
print(result.reward)
```

`rank` optionally selects a SOCS approximation; gradients match the selected truncated forward model, not the full Abbe model. `BinaryRules` and `polish_binary` add hard raster-proxy limits to the binary refinement stage. Optical settings and dose are fixed during mask optimisation. GP-EI is a low-dimensional signed-distance family baseline, not full pixel-space Bayesian optimisation. See `docs/mvp-0.4-report.md` for mathematics, constraints, experiments, and limitations. Prior API documentation is preserved in `docs/mvp-0.3-readme.md` and earlier archived READMEs.

## Results

- `results/mvp04/inverse.json`: complete per-corner results, objective histories, directional finite differences and reproducibility metadata.
- `results/mvp04/inverse.npz`: target, binary masks, continuous parameters and nominal intensities (load with `allow_pickle=False`).
- `results/mvp04/patterns.png`: actual simulated arrays, not concept art.
- `results/mvp04/tests.txt`, `dependency-attempt.txt`, `regression.json`, `legacy-replay.json`: test and preservation evidence.
- Prior release commands remain available: `python -m siliconzero.optics_demo`, `python -m siliconzero.layout_demo`, and `python -m siliconzero.experiment --episodes 2000 --output results/mvp04/legacy-replay.json`.

180 tests passed locally; two optional test modules skipped. Full inherited 6,000-episode benchmark reproduced byte-identically. No new RL training was performed.
