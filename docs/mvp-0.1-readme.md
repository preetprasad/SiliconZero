# SiliconZero — MVP 0.1 (package 0.1.0)

Physics-informed sequential semiconductor fabrication research. This release is an **uncalibrated F0 educational simulator**, not a commercial EUV scanner, actual fabrication recipe, or evidence of device functionality.

## Quick start

```sh
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e '.[test]'
python -m pytest -q -rs
python -m siliconzero.demo --seed 42 --output results/mvp01/demo.json
python -m siliconzero.experiment --episodes 2000 --output results/mvp01/legacy-replay.json
```

Optional Gymnasium adapter and its tests:

```sh
python -m pip install -e '.[test,gym]'
python -m pytest tests/test_gym.py -q
```

```python
from siliconzero.core import ProcessEngine, synthetic_scenario
from siliconzero.contracts import ExposureAction, EtchAction
from siliconzero.provenance import manifest

engine = ProcessEngine()
obs = engine.reset(synthetic_scenario(42))
engine.step(ExposureAction(4))  # relative dose 1.6
transition = engine.step(EtchAction(1))  # zero pixel bias
print(transition.reward, manifest(engine)['run_sha256'])
```

The Gym adapter exposes `reset(seed=...) -> (observation, info)` and `step(action) -> (observation, reward, terminated, truncated, info)`. Its action is `[dose_index, etch_index]`; only the stage-relevant element is used. No privileged simulator information is included in the observation or info. It is implemented against the documented Gymnasium 1.x API but not executed locally because package installation was unavailable.

## What's new

- `contracts.py`: schema 1.0, explicit units, immutable configuration and private state, typed actions and policy observations.
- `sampling.py`: shared seeded synthetic scenario generator preserving the legacy sampling sequence.
- `core.py`: stage-validated process engine with pluggable reference backend and terminal geometric reward.
- `gym_env.py`: optional adapter; checker and integration tests supplied but not run in the current environment.
- `verification.py`: four-connected raster component checks, acceptance rules and Cartesian process-window sweeps.
- `provenance.py`: deterministic SHA-256 input, recipe and final-pattern fingerprints; environment metadata.
- `demo.py`: reproducible report with a 25-corner sweep; CI configuration supplied for future execution.

## Verification

54 tests passed locally; one optional Gymnasium test module skipped (three tests were not collected). The complete legacy 6,000-episode benchmark was rerun and produced a byte-identical JSON file. The seed-42 example achieved 0.8624535 IoU and passed zero of 25 illustrative corners at the strict 0.90-IoU plus component-match gate. This is not a statistically estimated yield. See [release report](docs/mvp-0.1-report.md) and [raw demo](results/mvp01/demo.json).

## Research documentation

[Architecture and release report](docs/mvp-0.1-report.md) · [Research plan](docs/research-plan.md) · [Source register](docs/sources.md) · [Original README](docs/mvp-0.0.1-readme.md).

No external solver, calibrated manufacturing data, electrical verification, GPU training or GDSII geometry is integrated yet. Legacy results remain exploratory and the same synthetic pattern families are shared between training and testing. No remote repository or website was modified. Review licensing prior to publication.
