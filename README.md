# SiliconZero — MVP 0.9 (0.9.0)

Fresh procedural design groups, controlled simulation budgets, scaling and ablation experiments, policy-collapse diagnostics, supervised and nominal exhaustive controllers, and a privileged recipe-space ceiling. Synthetic uncalibrated research only; no external dataset or physical fabrication validation.

## Reproduce MVP 0.9

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,learning,gym,interoperability]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q -rs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m siliconzero.science_demo
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m siliconzero.science_audit --repeat-training
```

The default benchmark generates 24 original design groups (48 tiles), 12/4/8 groups in train/validation/test, 40 forward-equivalent mask optimisation units per tile, 120/480 training rollouts, three seeds, and 12 paired test trials per tile and regime. `--groups 6 --low 8 --high 30 --trials 2` runs a smaller smoke configuration. Both commands overwrite MVP09 results, so copy the supplied results first. The new benchmark checkpoints include model and optimiser state but are for inference/replay, not exact continuation of this separate training schedule; inherited MVP08 resume support remains unchanged.

See `docs/mvp-0.9-report.md`, `results/mvp09/summary.json`, `results/mvp09/ablations.json`, and `results/mvp09/policy-audit.json`. The oracle is not a deployable controller. It sees all 15 outcomes for the same seeded scenario and selects a passing recipe if possible. It is an action-space diagnostic, not a physical yield estimate.

## Previous release instructions (preserved)

# SiliconZero — MVP 0.8 (0.8.0)

Risk-sensitive, constrained PPO, explicit spatial history, randomised process domains, complete episode-boundary training checkpoints, and conventional regression control. All prior capabilities are preserved. Synthetic, uncalibrated research only.

## Run MVP 0.8

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,learning,gym,interoperability]'
python -m pytest -q -rs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m siliconzero.robust_demo
```

Default benchmark: three variants × three seeds × 384 training episodes, 24 evaluation trials per tile and noise regime. Nine complete new checkpoints, archived PPO comparisons, fixed/feedback and ridge baselines, 4,896 held-out rollouts. `--episodes 40 --trials 4` is a smoke configuration; copy the supplied results before rerunning as the output is overwritten. See `docs/mvp-0.8-report.md` for findings and limitations.

### Exact episode-boundary resume (new RiskPPO only)

```python
from siliconzero.core import synthetic_scenario
from siliconzero.robust import HistoryEnv, train, RiskPPO

target = synthetic_scenario(42).target
envs = [('example', HistoryEnv(target, target))]
# Keep the same total planned horizon, configuration, and ordered datasets.
agent, session = train(envs, seed=81, episodes=128, stop=45, path='resume.pt')
agent, session = train(envs, seed=81, episodes=128, resume='resume.pt', path='resume.pt')
agent, session = RiskPPO.load('resume.pt')
```

Checkpoint includes model, Adam state, local Torch action RNG, NumPy minibatch and schedule RNG, dual variables, pending episodes, update counters, training trace and data/config fingerprints. Resume is exact on the tested CPU/software stack at completed episode boundaries, not mid-physical-transition or across arbitrary platforms. Old DQN/PPO checkpoints remain inference-only. Load trusted files only; the implementation uses `weights_only=True`.

### Inference using a new checkpoint

```python
from siliconzero.robust import HistoryEnv, RiskPPO, Sensor
from siliconzero.stochastic_demo import STRESS
agent, _ = RiskPPO.load('results/mvp08/risk-ppo-81.pt')
env = HistoryEnv(target, target)
o = env.reset(1234, STRESS, Sensor())
while o.stage != 2:
    o, reward, done, info = env.step(agent.act(o)[0])
print(info)
```

The example layout/mask is not the held-out benchmark. No physically calibrated spatial metrology is claimed. Constraint satisfaction is measured rather than guaranteed. All new greedy policies collapsed to fixed recipes in the benchmark, and none improved acceptance. External Gymnasium/gdstk/LithoBench/OpenILT verification remains blocked.

---

## Archived MVP 0.7 instructions and earlier APIs

# SiliconZero — MVP 0.7 (0.7.0)

Stochastic two-stage reinforcement learning: native PyTorch DQN and categorical PPO, tabular Q-learning, public observation contract, seeded curriculum, replay and inference checkpoints. Uncalibrated synthetic manufacturing research, not industrial validation.

## Run MVP 0.7

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,learning,gym,interoperability]'
python -m pytest -q -rs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m siliconzero.learning_demo
```

The benchmark trains each of three methods for 800 episodes on each of three seeds; evaluates four held-out synthetic test tiles under mild and stress noise, 48 trials per tile and regime. All runs are reported. For a smoke run use `--episodes 40 --trials 4` (overwrites default result files; retain the supplied results first). External integration tests still require the actual dependencies and OpenILT assets. The new native environment is not a Gymnasium subclass; legacy Gymnasium remains available separately.

```python
from siliconzero.core import synthetic_scenario
from siliconzero.learning import ManufacturingEnv, load_policy
from siliconzero.stochastic_demo import MILD

target = synthetic_scenario(42).target
env = ManufacturingEnv(target, target)
policy, metadata = load_policy('results/mvp07/dqn-71.pt')
obs = env.reset(42, MILD)
while obs.stage != 2:
    obs, reward, done, info = env.step(policy(obs))
print(info)
```

This example uses a different target/mask than the benchmark; no performance guarantee. Checkpoints are CPU inference-only state dictionaries, loaded with `weights_only=True`; they do not include optimizer/replay/RNG state for exact resumption. Only load trusted files. SAC is deferred because the current fabrication contract has discrete dose and etch actions. See [MVP 0.7 report](docs/mvp-0.7-report.md) for methodology and limitations.

---

## Inherited MVP 0.6 documentation

# SiliconZero — MVP 0.6 (0.6.0)

Cumulative semiconductor simulation research platform. This release adds a seeded stochastic optical/exposure backend, noisy metrology, raster straight-edge roughness, paired Monte Carlo trials and uncertainty/tail-risk evaluation. All models are uncalibrated proxies; no actual wafer yield, LithoBench samples or OpenILT execution results are claimed.

## MVP 0.6 quick start

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q -rs
OPENBLAS_NUM_THREADS=1 python -m siliconzero.stochastic_demo
```

Use `.[test,gym,interoperability]` if optional dependencies are available. To run actual OpenILT, see below. The stochastic demo verifies the inherited synthetic manifest and archived mask hashes before simulating four fixed test tiles; it does not train or tune a policy. Results are in `results/mvp06/stochastic.json` (all trials) and `stochastic.npz` (example printed rasters). For a quick smoke run use `--trials 8`; this overwrites the output, so retain the original results or copy the results directory first.

```python
from siliconzero.core import synthetic_scenario
from siliconzero.contracts import ProcessConfig, ExposureAction, EtchAction
from siliconzero.optics import ImagingConfig, Illumination
from siliconzero.stochastic import NoiseConfig, make_engine
from siliconzero.risk import summarize
import numpy as np

target = synthetic_scenario(42).target
noise = NoiseConfig(focus_sd_nm=40, dose_log_sd=.035,
                    overlay_sd_nm=4, spatial_dose_log_sd=.025,
                    threshold_log_sd=.025, photons_per_unit=400,
                    metrology_ratio_sd=.025)
settings = ImagingConfig(Illumination.poles(.7,4,45))
engine = make_engine(target, target, ProcessConfig(), settings, noise, seed=42)
obs = engine.step(ExposureAction(4)).observation
result = engine.step(EtchAction(1))
print(obs.encode(), result.reward)
```

Create one engine per trial. The scenario must match its frozen realization. Only the encoded observation should be given to the policy; `state`, `backend.realization`, `measured_area_ratio()` and the raw benchmark are privileged research interfaces. The inherited deterministic `process_window` helper is not compatible with this fixed-realization backend; use the stochastic demo or explicit `make_engine` calls. Existing deterministic APIs and benchmark code are unchanged.

See [MVP 0.6 report](docs/mvp-0.6-report.md) for formulas, results and limitations.

---

## Inherited MVP 0.5 documentation


Cumulative computational lithography research platform. This release adds a strict LithoBench-format loader, integrity manifests, original-design grouped splits, raster lithography metrics, an opt-in OpenILT adapter, and a forward-equivalent-budget comparison. **No actual LithoBench samples or OpenILT execution results are included.** The supplied data are explicitly generated synthetic fixtures, not industry data.

## Quick start

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,gym,interoperability]'
python -m pytest -q -rs
OPENBLAS_NUM_THREADS=1 python -m siliconzero.benchmark_demo
```

If optional integrations cannot be installed, use `.[test]`; the core tests run without Gymnasium or gdstk. For actual OpenILT, install its dependencies in the same Python environment, use a trusted checkout with kernel assets, and set `SILICONZERO_OPENILT_ROOT=/absolute/path/to/OpenILT` when running pytest. Never execute an untrusted checkout or load untrusted PyTorch kernel assets.

## Actual LithoBench data (not included)

Obtain the archive from the [upstream instructions](https://github.com/shelljane/lithobench#download-the-dataset). Extract it into a trusted local directory after reviewing the archive. The root must be the subset directory, containing `glp/`, `target/`, and `pixelILT/` for mask optimisation. Simulation tasks use `pixelILT/`, `litho/`, and `printed/` (or `resist/` for soft simulation). Files are paired by stem; no automatic resizing or silent intersection. GLP is retained as opaque bytes, not parsed. Supply the actual physical pixel pitch in nanometres; do not guess it from dimensions. `design-map.json` must map each stem to its verified original design ID, not a unique tile ID or guessed filename prefix. If provenance is unavailable, omit the map and use ingestion only; grouped splitting will fail closed.

```sh
python -m siliconzero.dataset_cli manifest --root /path/to/MetalSet \
  --subset MetalSet --pixel-nm 1 --design-map /path/to/design-map.json \
  --manifest manifest.json
python -m siliconzero.dataset_cli verify --root /path/to/MetalSet --manifest manifest.json
python -m siliconzero.dataset_cli split --root /path/to/MetalSet --manifest manifest.json --output split.json
```

The `1` nm above is illustrative, only use if verified for your source. Optional `--checksums` accepts a trusted JSON mapping of relative path to SHA-256 for the exact selected task files. Without this, a manifest establishes a local snapshot, not upstream authenticity. To evaluate a reference mask with upstream optics (no resize):

```sh
python -m siliconzero.dataset_cli openilt --root /path/to/MetalSet \
  --manifest manifest.json --sample SAMPLE_STEM --openilt-root /path/to/OpenILT \
  --upstream-epe --output external.json
```

Omit `--upstream-epe` if upstream EPE dependencies are unavailable; the adapter still returns local raster metrics for the actual external output. Upstream EPE uses native pixel coordinates; use the matching native pitch/protocol. The adapter records configuration, source and kernel hashes; it fails on missing/incompatible external code rather than substituting SiliconZero. **Actual execution is pending.**

## Equal-budget evaluation

```sh
python -m siliconzero.benchmark_demo --root /path/to/subset --manifest manifest.json --output results/custom/benchmark.json
```

The default deterministic design split uses seed 42. The local scalar inverse solver has the inherited source-grid memory limit and requires even-sized arrays for the two-pixel tiles. Large native images may exceed that limit; no implicit crop or rescale is performed. Use a documented, physically consistent, separately manifested subset or crop if needed. This is not a calibrated LithoBench optical model and does not claim canonical scores.

The built-in demo uses 20 generated tiles grouped into 10 designs, 4 test tiles, 24 optimisation runs and 4 no-optimisation baseline runs. Each optimisation uses 40 forward-equivalent units. Local EPE is a symmetric nearest raster-edge-midpoint estimate, not the native OpenILT sparse normal-probe violation count. PVB supports both named two-corner disagreement and the all-corner variation envelope.

See `docs/mvp-0.5-report.md`, `results/mvp05/benchmark.json`, `benchmark.npz`, `manifest.json`, `split.json`, `tests.txt` and `dependency-attempt.txt`. Earlier API documentation and experiments remain in archived READMEs and release directories. All previous commands remain available.
