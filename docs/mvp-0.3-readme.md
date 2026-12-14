# SiliconZero — MVP 0.3 (package 0.3.0)

Physics-informed sequential semiconductor fabrication research. Cumulative release from MVP 0.2.0. Adds an uncalibrated scalar thin-mask partially coherent optical engine; resist and etch remain F0 proxies. Not an industrial DUV/EUV simulator or manufacturing recipe.

## Quick start

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,gym,interoperability]'
python -m pytest -q -rs
python -m siliconzero.optics_demo
```

If optional dependencies are unavailable, install `.[test]` for core tests. Both optional modules are skipped without their real dependencies; no mocks are used as substitutes.

## Partially coherent imaging

```python
from siliconzero.optics import Illumination, Pupil, ImagingConfig, abbe, compile_socs
from siliconzero.core import ProcessEngine, synthetic_scenario
from siliconzero.optics import PartialCoherenceBackend
from siliconzero.contracts import ExposureAction, EtchAction

settings = ImagingConfig(
    illumination=Illumination.annular(inner=0.2, outer=0.8, radial=3, angular=12),
    pupil=Pupil(astigmatism=0.04, coma=0.03, spherical=0.02),
    boundary='periodic',
)
scenario = synthetic_scenario(42)
image = abbe(scenario.target, focus_nm=80, settings=settings)
compiled = compile_socs(scenario.target.shape, focus_nm=80, settings=settings, rank=8)
approximation = compiled.image(scenario.target)
print(compiled.retained_fraction)  # TCC trace fraction, not image accuracy

engine = ProcessEngine(backend=PartialCoherenceBackend(settings))
engine.reset(scenario)
engine.step(ExposureAction(3))
print(engine.step(EtchAction(2)).reward)
```

- Source coordinates are normalized to NA/lambda; custom positive weights are normalized to sum to one. Center, disk (annular inner=0), annulus, dipole and quadrupole sources are supported.
- Pupil supports circular or centrally obscured aperture, exponential radial amplitude apodization, paraxial defocus and unnormalized polynomial wave aberrations (coefficients in waves).
- `abbe` integrates weighted coherent intensities. `compile_socs` factors the Hopkins TCC via the source-space Gram eigensystem; full rank reproduces discrete Abbe. Reuse compiled kernels only for the same grid, optical configuration and focus. `hopkins_direct` is a tiny-grid (<=256 padded pixels) explicit quadratic-form oracle.
- Periodic boundaries are the default; `boundary='zero', pad_pixels=N` pads with opaque exterior and crops after FFT imaging. This is a finite periodic embedding, not an exact nonperiodic solver. Guard-region convergence must be checked. No per-image intensity normalization.
- Direct optics API accepts thin complex amplitude masks with magnitude <=1; the existing ProcessEngine still uses binary scenario targets. A source-grid memory cap bounds dense transfer-stack allocation.

## Results and limits

132 core tests passed (93 inherited + 39 new); two optional modules remain skipped because installation failed. Full legacy 6,000-episode benchmark is byte-identical. The three discrete imaging formulations agree at floating-point precision; all six illumination candidates fail the strict 25-corner manufacturing acceptance test on one synthetic layout. See [release report](docs/mvp-0.3-report.md), [raw results](results/mvp03/optics.json), [test log](results/mvp03/tests.txt), [dependency log](results/mvp03/dependency-attempt.txt).

Legacy commands and GDSII subset remain available:

```sh
python -m siliconzero.layout_demo
python -m siliconzero.demo --seed 42 --output results/mvp01/demo.json
python -m siliconzero.experiment --episodes 2000 --output results/mvp03/legacy-replay.json
```

[Previous release README and GDSII API](docs/mvp-0.2-readme.md) · [Research plan](docs/research-plan.md) · [Sources](docs/sources.md). No remote CI, repository or website modifications were performed. No calibrated optical/process data or electrical verification is included.
