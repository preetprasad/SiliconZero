# SiliconZero — MVP 0.2 (package 0.2.0)

Physics-informed sequential semiconductor fabrication research. Cumulative release from MVP 0.1.0. **Uncalibrated F0 educational simulator**, not a calibrated DUV/EUV scanner or physical manufacturing recipe.

## Quick start

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q -rs
python -m siliconzero.layout_demo
```

Optional integration tests (Gymnasium and independent gdstk oracle):

```sh
python -m pip install -e '.[test,gym,interoperability]'
python -m pytest -q -rs
```

## Layout API

```python
from siliconzero.gds import read_gds
from siliconzero.geometry import LayerKey, LayerSpec, Window, rasterize, layout_scenario
from siliconzero.contracts import Grid, Disturbance, ExposureAction, EtchAction
from siliconzero.core import ProcessEngine

layout = read_gds('results/mvp02/hierarchy.gds')
window = Window(Grid(64, 64, 20), (0, 0))
mapping = {LayerKey(1,0): LayerSpec('active','silicon'),
           LayerKey(2,7): LayerSpec('contact','metal','contact')}
layers = rasterize(layout.flatten('TOP'), window, mapping, mode='area')
scenario = layout_scenario(layers['active'], window, Disturbance(0,1), family=0)
engine = ProcessEngine()
engine.reset(scenario)
engine.step(ExposureAction(4))
result = engine.step(EtchAction(2))
print(result.reward)
```

GDSII subset: BOUNDARY, SREF, AREF; relative rotation, magnification, reflection and nested arrays. Coordinates are physical nanometres, row zero at lowest Cartesian y. The reader intentionally rejects PATH, TEXT, BOX, NODE, optional metadata/properties, absolute STRANS flags, non-simple boundaries, trailing padding and other unsupported records. No full GDSII conformance is claimed. Mapping is explicit and synthetic, not a PDK. Raster modes: inclusive pixel-center point sampling and geometric pixel-intersection area fraction (threshold defaults to 0.5); overlap union before sampling, clipping to the explicit window. Fractional coverage is not itself an optical mask; only the binary layer is passed to the unchanged F0 backend. The legacy family label is manually supplied. No actual material stacking, process flow or electrical verification.

## Regression and verification

93 tests passed locally; 2 optional test modules skipped because Gymnasium and gdstk could not be installed. Legacy 6,000-episode replay was byte-identical. New layout experiment evaluates three raster resolutions, all 15 recipes and 25 deterministic process corners. See [release report](docs/mvp-0.2-report.md), [raw results](results/mvp02/layout.json), [test log](results/mvp02/tests.txt) and [dependency attempt](results/mvp02/dependency-attempt.txt).

Legacy commands remain unchanged:

```sh
python -m siliconzero.demo --seed 42 --output results/mvp01/demo.json
python -m siliconzero.experiment --episodes 2000 --output results/mvp02/legacy-replay.json
```

[Previous release README](docs/mvp-0.1-readme.md) · [Research plan](docs/research-plan.md) · [Source register](docs/sources.md). CI configuration includes the optional dependencies; remote CI has not run. No remote repository or portfolio changes were made.
