# SiliconZero 1.5.0 — Computational Lithography Research Platform

First locally verified research release candidate. **Synthetic, uncalibrated scientific software, not a physical chip manufacturer.** Cumulative MVP 0.0.1–1.4 implementations and archived evidence are retained. No remote repository or portfolio deployment is included.

## Quick start

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,learning,gym,interoperability]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q -rs
siliconzero doctor
siliconzero list
siliconzero verify
siliconzero audit
siliconzero replay-legacy
```

If optional packages are unavailable, install `.[test]` and use the non-learning commands; PyTorch is needed for prior neural experiments and the default continuous benchmark imports the archived domain definitions. The inherited optional integration tests skip without the corresponding packages/assets. Run from the extracted project root, or use `--results /path/to/results` before the subcommand. The `python -m siliconzero.cli` equivalent does not require entry-point installation.

## Interactive portfolio frontend

Open `frontend/index.html` in a normal browser or serve it as a static web page. It embeds the actual recorded 1.0 sample arrays and archived 0.9 policy audit, so it requires no backend, external libraries, or internet access. Select layout, noise and controller; inspect target, mask, aerial image, resist, printed pattern and mismatch. Choose a benchmark regime and policy to inspect metrics and empirical recipe frequencies. It is a recorded-data viewer, **not a live physical solver**. Browser verification was performed using Chromium `set_content` because this runtime blocks file navigation. Rebuild with `siliconzero frontend`. For live numerical execution use the CLI.

## Unified API and CLI

```sh
siliconzero simulate sz09_d000_t0 --dose 1.23 --focus 50 --x 5 --noise mild --arrays trial.npz
siliconzero benchmark --trials 3 --power 4
siliconzero audit
siliconzero frontend
siliconzero registry
siliconzero verify
```

Benchmark overwrites the 1.0 experiment files; use a separate copy to preserve the archived reference. `registry` rebuilds the local hash snapshot, so verify before rebuilding if checking authenticity of your existing copy. It is not signed. `--power` controls Sobol point count (2**power). The continuous candidate evaluation uses dose 0.65–1.60, focus ±120 nm, x/y ±20 nm, and the original three etch choices; it is a finite feasibility search, not a proof of optimality. The scope is 193 nm scalar imaging, not EUV.

```python
from siliconzero.release import load_sample, simulate, Setpoints
from siliconzero.stochastic_demo import MILD
target, mask, metadata = load_sample("results", "sz09_d000_t0")
trial = simulate(target, mask, control=Setpoints(1.23, 50, 5, 0),
                 etch=1, noise=MILD, seed=42)
print(trial["iou"], trial["passed"])
# trial["arrays"] contains target, mask, aerial, opening, printed
```

The facade also exposes `read_gds`, `Window`, `LayerKey`, `LayerSpec`, `rasterize`, `abbe`, `metrics`, `topology`, `Acceptance`, `lower_cvar`, `registry`, `verify_registry` and `audit_continuous`. All legacy module APIs remain available. See earlier sections for training and mask optimisation.

## Scientific release documents

- `docs/mvp-1.0-report.md`: experiment protocol, results, limitations and release checks.
- `docs/research-manuscript.md`: non-peer-reviewed manuscript draft.
- `results/mvp10/candidates.json`: all 12,096 finite candidate outcomes; `continuous.json`: selected outcomes and plans; `gallery.json`: recorded arrays; `continuous-summary.json`: summaries.
- `results/mvp10/frontend-test.json`: browser check; screenshots in same directory.
- `results/registry.json`: integrity snapshot of experiment folders; `results/mvp10/audit.json`: candidate/summary audit.

No new RL training was performed: the expanded control study found zero accepted recipes. Highest sampled IoU 89.49%; OOD best-IoU hindsight mean increased from 66.81% to 69.25%. These findings are conditional on the sampled controls and fixed masks. Gymnasium, gdstk, LithoBench and OpenILT remain unverified in this environment. No external data or physical measurements are represented as acquired. The owner should select a license and review authorship before public distribution.

## Previous release instructions (preserved)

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

## MVP 1.1 — Stochastic inverse lithography and feasibility recovery

The existing 1.0 API and commands are preserved. The new `siliconzero.stochastic_inverse`
module optimises the conditional expected binary pixel mismatch under a fixed ensemble of
noise fields, with Poisson photon probabilities and an exact discrete optical/shift adjoint.
The quiet case uses a sigmoid surrogate. Alternating bounded coordinate search and binary
mask refinement are optional; etching is selected separately on fit-time disturbances.

```bash
siliconzero recovery --layouts 4 --trials 12 --steps 16 --polish 18 --power 4 --diagnostic-trials 4
siliconzero audit-recovery
siliconzero frontend
siliconzero registry
siliconzero verify
```

The `recovery` command writes results/mvp11 (overwrites existing run files); use a copy of
the results tree to preserve the distributed evidence. The CLI frontend now appends the
1.1 comparison to the original laboratory. The new module does not require PyTorch.
The older `siliconzero.frontend.build` function still generates the original 1.0 dashboard.
See [report](docs/mvp-1.1-report.md) for the experimental design, positive and negative results,
limitations and workload accounting. No new RL training or external physical validation.

## MVP 1.2 — topology-sensitive inverse lithography

New opt-in APIs in `siliconzero.topology_inverse`: `scaled_noise`, `PhysicalTrial`, `connectivity_loss`, `TopologyInverse`, `cd_probes`, `cd_report`, `fit`. Existing deterministic, stochastic, continuous and learning APIs remain unchanged. The new 10 nm simulator uses area-scaled effective photon counts and a fixed physical Manhattan etch radius. The topology objective is a local differentiable surrogate, and CD probes are illustrative raster-width measurements. The full benchmark used 12 fresh design groups and found no accepted candidate; no new RL was trained.

```bash
python -m siliconzero.cli topology --groups 12 --trials 8 --steps 8 --polish 6 --diagnostic-trials 2
python -m siliconzero.cli audit-topology
python -m siliconzero.cli frontend
python -m siliconzero.cli registry
python -m siliconzero.cli verify
```

See `docs/mvp-1.2-report.md` and `results/mvp12/summary.json`. Reruns overwrite default outputs; retain the supplied evidence. The offline dashboard includes recorded 128×128 masks and prints and a photon statistics table.

## MVP 1.3 — spatially coupled resist

Opt-in `siliconzero.resist.Bake`, `CoupledTrial`, `ResistInverse` and balanced mask fitting add diffusion/loss and nonlinear deprotection. See [report](docs/mvp-1.3-report.md). `python -m siliconzero.cli resist` runs the benchmark; `audit-resist` verifies recorded summaries; `frontend` rebuilds the cumulative offline dashboard. The model remains uncalibrated; reduced resolution sensitivity is not proven physical convergence. No strict manufacturing acceptance was observed and no new RL was trained.

## MVP 1.4: nonlinear reaction–diffusion

See [MVP 1.4 report](docs/mvp-1.4-report.md). Opt-in `siliconzero.reaction` provides isothermal Arrhenius kinetics, periodic diffusion, exact acid–quencher neutralization and coupled photon-count aggregation. Run `siliconzero reaction --groups 6 --trials 4 --rounds 2`, `siliconzero audit-reaction`, `siliconzero frontend`, `siliconzero registry`, `siliconzero verify`. Use a separate project copy to avoid overwriting archived evidence. The offline frontend includes actual recorded process-window and convergence results. No physical calibration or reliable stress acceptance; no further RL training.


## MVP 1.5: nonlinear chemical adjoints and robust process windows

See [MVP 1.5 report](docs/mvp-1.5-report.md). `siliconzero.chemical_adjoint` implements an opt-in ramped periodic split solver and a discrete reverse-mode VJP with respect to initial acid and quencher. `ChemicalInverse` propagates gradients through optical exposure and the mean-field resist response. `calibrate` fits positive reference-rate parameters to supplied deprotection arrays and reports local identifiability diagnostics. The bundled calibration is synthetic, not physical. Run `siliconzero chemical --groups 8 --trials 4 --rounds 4`, `siliconzero audit-chemical`, `siliconzero frontend`, `siliconzero registry`, `siliconzero verify`. Use a separate project copy. No strict manufacturing acceptance was observed; further RL is deferred.

## MVP 1.6: column development and process sensitivities

`siliconzero.development.Development` evaluates a normalised saturating dissolution-rate law and remaining vertical film thickness in nm. It is a depth-uniform independent-column approximation, not a 3-D development front solver. `sensitivities` differentiates the actual discrete split chemistry solver with respect to five reference rates, ramp endpoints, bake duration and a multiplicative exposure scale. `DevelopmentInverse` uses the inherited optical/chemical adjoints and a smooth clearance surrogate. `calibrate_uncertainty` provides local log-rate Gauss–Newton covariance under known iid measurement noise; rank-deficient experiments return no covariance. Parameters remain synthetic and uncalibrated.

Reproduce with `python -m siliconzero.cli development --groups 10 --trials 4 --rounds 3`; inspect `python -m siliconzero.cli audit-development` and `python -m siliconzero.cli frontend`. Run in a separate copy to preserve archived results. See `docs/mvp-1.6-report.md`. No additional RL until reliable strict feasibility is demonstrated.
