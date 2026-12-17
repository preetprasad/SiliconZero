# SiliconZero

**A small, uncalibrated research simulator for studying how a controller should choose chip-fabrication settings when the process is noisy.**

SiliconZero simulates a simplified two-step chip patterning process (expose a pattern with light, then etch it) and asks a narrow research question: given a target shape and a process that drifts and jitters, which mask and which exposure and etch settings give the best printed result, and does a learned controller that reacts to measurements do better than a fixed recipe? The repository contains the simulator, the optimisation and learning methods, the experiments that were run, the recorded results, and an offline viewer for them.

> **Status: research software, not a manufacturing tool.** Every model here is an uncalibrated proxy. Nothing has been validated against a real scanner, a real wafer, a foundry process or an external dataset. No result in this repository is a yield estimate or a manufacturing recipe. The headline finding so far is negative: no learned controller showed an advantage over a fixed recipe, and across releases 0.9 to 1.6 almost nothing met the acceptance rule, with the few passes confined to mild noise (see [section 7](#7-what-is-built-simulated-and-planned)).

## Contents

1. [The idea in one paragraph](#1-the-idea-in-one-paragraph)
2. [Limits](#2-limits)
3. [Concepts from scratch](#3-concepts-from-scratch)
4. [How it works end to end](#4-how-it-works-end-to-end)
5. [Architecture and code map](#5-architecture-and-code-map)
6. [The original plan and where the code differs](#6-the-original-plan-and-where-the-code-differs)
7. [What is built, simulated, and planned](#7-what-is-built-simulated-and-planned)
8. [Build and try it](#8-build-and-try-it)
9. [How it was built](#9-how-it-was-built)
10. [Verification status](#10-verification-status)
11. [Roadmap](#11-roadmap)
12. [Further reading](#12-further-reading)
13. [License](#13-license)

## 1. The idea in one paragraph

Making a chip layer means projecting a pattern onto a light-sensitive coating and then etching away material where the coating opened. Both steps are imperfect: focus and dose drift, the image is blurred by the optics, and the result is only measured coarsely. SiliconZero treats this as a sequential decision problem. A controller picks an exposure dose, sees a noisy measurement of how much area opened, then picks an etch bias. The printed shape is scored against the target. The project builds that environment step by step, adds better optics, mask optimisation, noise and learning methods, and then tests honestly whether any controller beats simple baselines under the same budget.

## 2. Limits

Stated up front, because they bound every result below.

- **Not calibrated.** Dose and resist threshold are relative numbers. The resist models from 1.3 to 1.6 (acid diffusion, bake, deprotection, from 1.4 an acid-quencher reaction, and from 1.6 a development step) are proxies with invented parameters. There is no material thickness and no plasma etch model.
- **Not EUV, not a scanner model.** The optics are scalar, thin-mask, 193 nm, on a 64×64 grid of 20 nm pixels by default. There are no vector effects, no mask 3-D effects and no real pupil aberrations beyond paraxial defocus.
- **No electrical simulation.** Checks are geometric: overlap with the target and connected-component counts. There is no device physics, DRC, LVS or SPICE.
- **Two decisions per episode.** One exposure dose from five values and one etch bias from three (15 recipes in total). Release 1.0 adds bounded continuous dose, focus and x/y shift setpoints for feasibility searches, but no controller is trained on them.
- **Synthetic layouts only.** Lines, contacts, corners, elbows, U shapes and similar generated motifs. The LithoBench and OpenILT adapters exist but were never run against the real data or code.
- **Small experiments.** A handful of designs, three training seeds, tens of trials per tile. Confidence intervals are exploratory.
- **No physical validation.** No wafer, no measurement, no collaboration with a fab.

## 3. Concepts from scratch

Each subsection names the files where the idea lives.

### 3.1 Masks, aerial images and resist

A **mask** is the pattern you shine light through. The lens cannot pass fine detail, so what lands on the wafer (the **aerial image**) is a blurred version. The light-sensitive coating (**resist**) opens wherever the received dose is above a threshold. The simplest model here does exactly that: Fourier-transform the mask, cut off frequencies beyond the lens limit, add a defocus phase, transform back, square the magnitude, and threshold.

Files: `siliconzero/physics.py` (`aerial`, `develop`).

### 3.2 Etch

After exposure, etching transfers the opening into the layer beneath. Here it is a one-pixel shrink, no change, or a one-pixel grow of the opened region. It is a 2-D proxy and nothing more.

Files: `siliconzero/physics.py` (`etch_proxy`).

### 3.3 The process as a decision problem

The true focus error and dose drift are hidden from the controller. It sees only the stage, the pattern family, its own previous action and a coarse bin of how much area opened. It acts twice and receives a score at the end. This is a partially observed decision problem, and the interface is typed so that invalid actions and out-of-order steps raise errors.

Files: `siliconzero/contracts.py` (state, action and observation types), `siliconzero/core.py` (`ProcessEngine`), `siliconzero/gym_env.py` (optional Gymnasium wrapper).

### 3.4 Scoring: IoU, topology and acceptance

**IoU** (intersection over union) is the overlap between printed and target shapes, from 0 to 1. It says nothing about whether two wires merged or one broke, so the code also counts connected components. A result is **accepted** only if IoU is at least 0.90 and the component counts match. A **process window** sweep repeats the same recipe across a grid of focus and dose errors.

Files: `siliconzero/physics.py` (`metrics`), `siliconzero/verification.py` (`topology`, `Acceptance`, `process_window`).

### 3.5 Layouts and GDSII

Real chip layouts are stored as polygons in GDSII files, often with cells nested inside cells. The reader here handles a strict subset (boundaries, single references and array references), rejects anything else, and rasterises polygons onto the pixel grid in nanometres.

Files: `siliconzero/gds.py`, `siliconzero/geometry.py`, `siliconzero/layout_demo.py`.

### 3.6 Partial coherence

A real illuminator is not a single point of light. The image is the weighted sum of images from many source points (the Abbe method). The same result can be computed faster by decomposing the system into a few kernels (SOCS). Both are implemented and compared against a direct Hopkins calculation on tiny grids.

Files: `siliconzero/optics.py` (`Illumination`, `abbe`, `compile_socs`, `hopkins_direct`), `siliconzero/optics_demo.py`.

### 3.7 Inverse lithography

Because the image is blurred, drawing the target directly on the mask does not print the target. **Inverse lithography** searches for a mask that does. The code computes exact gradients of the print error with respect to the mask and optimises with Adam, with a Bayesian search and a simple biased mask as comparisons.

Files: `siliconzero/inverse.py`, `siliconzero/inverse_demo.py`.

### 3.8 Budgets and benchmarks

Methods are compared at an equal number of simulator calls, where one forward image counts as 1 and one value-plus-gradient evaluation counts as 2. This is not equal wall time. Dataset ingestion is manifest-based with checksums and splits by design, so that neighbouring tiles of one design do not land in both train and test.

Files: `siliconzero/budget.py`, `siliconzero/benchmetrics.py`, `siliconzero/datasets.py`, `siliconzero/dataset_cli.py`, `siliconzero/benchmark_demo.py`, `siliconzero/openilt_adapter.py`.

### 3.9 Stochastic effects and risk

The stochastic backend adds seeded random focus, dose, overlay shift, spatially correlated dose and threshold variation, photon shot noise and noisy metrology. Two named noise levels are used throughout: `mild` and `stress`. Results are summarised with Wilson intervals for pass rates and **CVaR**, the mean of the worst 10% of outcomes, because an average hides rare failures.

Files: `siliconzero/stochastic.py`, `siliconzero/stochastic_demo.py`, `siliconzero/risk.py`.

### 3.10 Learned controllers

Three generations of controller are implemented: tabular Q-learning; DQN and PPO networks fed only public summaries and noisy metrology; and a risk-sensitive, constrained PPO with a 217-number observation that includes spatial history, trained across randomised process conditions with resumable checkpoints. Baselines are a fixed recipe, a validation-tuned fixed recipe, a hand-written feedback rule and a ridge-regression controller.

Files: `siliconzero/experiment.py`, `siliconzero/learning.py`, `siliconzero/learning_demo.py`, `siliconzero/robust.py`, `siliconzero/robust_demo.py`.

### 3.11 Scientific benchmarking

The last layer generates fresh designs that do not overlap earlier ones, fixes the simulation budget per method, runs ablations, checks whether each policy actually varies its actions (a **policy-collapse** audit), and enumerates all 15 recipes with hindsight to find the ceiling of the action space.

Files: `siliconzero/science.py`, `siliconzero/science_demo.py`, `siliconzero/science_audit.py`.

### 3.12 Continuous controls, the registry and the command line

Release 1.0 asks whether finer control would help: instead of five doses, search continuous dose, focus offset and x/y shift within fixed bounds. It also adds one `siliconzero` command for the common tasks, a small stable API, and a registry of SHA-256 hashes so that recorded result files can be checked for changes.

Files: `siliconzero/continuous.py`, `siliconzero/release.py`, `siliconzero/release_demo.py`, `siliconzero/cli.py`.

### 3.13 Noise-aware and topology-aware mask optimisation

Earlier mask optimisation targeted the noise-free image. Release 1.1 fits the mask against an ensemble of sampled disturbances, so the mask is tuned for the average noisy outcome. Release 1.2 works on a finer 10 nm grid and adds loss terms that penalise broken or merged features, plus a line-width (CD) check. These terms are differentiable stand-ins for topology, not guarantees.

Files: `siliconzero/stochastic_inverse.py`, `siliconzero/recovery_demo.py`, `siliconzero/topology_inverse.py`, `siliconzero/topology_demo.py`.

### 3.14 Spatially coupled resist

In a real resist, the chemistry triggered by light spreads a short distance before it is fixed, which smooths out pixel-level noise. Release 1.3 models this as acid diffusion and loss, a bake step and a deprotection threshold, in place of the bare per-pixel threshold.

Release 1.4 adds a quencher, a base that neutralises acid, and makes every rate depend on bake temperature. Release 1.5 lets the temperature ramp during the bake and adds gradients through this chemistry, so a mask can be optimised against it. It also adds a fitting routine for the reaction rates, tested only on data generated by the same model. Release 1.6 adds development: each pixel's resist column dissolves at a rate set by how deprotected it is, and the pixel clears only if the whole film is gone. It also measures how sensitive the result is to each rate and bake setting.

Files: `siliconzero/resist.py`, `siliconzero/resist_demo.py`, `siliconzero/reaction.py`, `siliconzero/reaction_demo.py`, `siliconzero/chemical_adjoint.py`, `siliconzero/chemical_demo.py`, `siliconzero/development.py`, `siliconzero/development_demo.py`.

### 3.15 The offline viewer

`frontend/index.html` is a single self-contained page with the recorded arrays embedded. It lets you pick a layout, noise level and method and look at the target, mask, aerial image, resist and printed result. It replays recorded data; it does not simulate anything.

Files: `frontend/index.html`, `siliconzero/frontend.py`, `siliconzero/recovery_frontend.py`, `siliconzero/topology_frontend.py`, `siliconzero/resist_frontend.py`, `scripts/`.

## 4. How it works end to end

One concrete path, as run by `python -m siliconzero.demo --seed 42`:

1. `synthetic_scenario(42)` generates a 64×64 target pattern and a hidden disturbance (focus error in nm and a dose multiplier).
2. `ProcessEngine.reset` computes the aerial image of the target through the reference optics at the hidden focus.
3. The controller submits `ExposureAction(4)`, the highest of five relative doses. The resist opens where dose × intensity ≥ threshold. The observation now includes a coarse bin of opened area relative to target area.
4. The controller submits `EtchAction(1)`, a one-pixel grow. The episode ends and the reward is the IoU of the final shape against the target.
5. The demo then reports geometry metrics, component topology, a 5×5 focus/dose process-window sweep, and a provenance record with the model id, configuration and package versions.

Every later layer swaps one part of this path: a layout-derived target instead of a generated one, a partially coherent or stochastic imaging backend instead of the reference one, an optimised mask instead of the raw target, a coupled resist model instead of the threshold, or a learned policy instead of the two hard-coded actions.

The same path on a recorded 0.9 design, with continuous setpoints and mild noise, is one command: `siliconzero simulate sz09_d000_t0 --dose 1.23 --focus 50 --x 5 --noise mild`.

## 5. Architecture and code map

```
 interface     cli   release (API, registry)   frontend (offline viewer)
 experiments   resist_demo  topology_demo  recovery_demo  release_demo  science_demo
               robust_demo  learning_demo  stochastic_demo  benchmark_demo
               inverse_demo  optics_demo  layout_demo  demo  experiment
 ─────────────────────────────────────────────────────────────────────────────────────
 control       experiment (tabular)   learning (DQN, PPO)   robust (risk PPO)   science
 evaluation    verification   risk   benchmetrics   budget   provenance
 mask design   inverse   stochastic_inverse   topology_inverse
 physics       physics (coherent)   optics (partial coherence)   stochastic   continuous   resist
 layout/data   geometry   gds   datasets   sampling   openilt_adapter
 contracts     contracts   core (ProcessEngine)   gym_env
```

Repository layout:

| Path | Contents |
|---|---|
| `siliconzero/` | The package: 46 modules, about 4,100 lines |
| `tests/` | 17 test modules |
| `frontend/` | The offline viewer, one self-contained HTML file (about 17 MB) |
| `scripts/` | Browser checks for the viewer (need Playwright) |
| `docs/` | Per-release readmes and reports, the research plan and the source register |
| `results/` | Recorded outputs of each release's experiments, including masks, policy checkpoints and sample arrays (about 67 MB) |
| `.github/workflows/` | CI test workflow and the release-tagging workflow |

Modules, with the release that introduced each:

| Module | Since | Purpose |
|---|---|---|
| `physics` | 0.1 | Coherent imaging, threshold resist, etch proxy, IoU metrics |
| `contracts` | 0.1 | Typed, validated grid, scenario, action, observation and state |
| `core` | 0.1 | `ProcessEngine` and the reference backend |
| `sampling` | 0.1 | Seeded synthetic layouts and disturbances |
| `experiment` | 0.1 | Tabular Q-learning smoke benchmark |
| `demo` | 0.1 | End-to-end typed-engine demonstration |
| `verification` | 0.1 | Topology check, acceptance rule, process-window sweep |
| `provenance` | 0.1 | Hashes and environment record for results |
| `gym_env` | 0.1 | Optional Gymnasium adapter |
| `gds` | 0.2 | Strict GDSII subset reader |
| `geometry` | 0.2 | Layers, polygons, windows, rasterisation |
| `layout_demo` | 0.2 | Hierarchical GDS fixture and experiment |
| `optics` | 0.3 | Partially coherent imaging: Abbe, SOCS, Hopkins reference |
| `optics_demo` | 0.3 | Numerical experiments for the optics backend |
| `inverse` | 0.4 | Gradient and Bayesian mask optimisation, binary polish |
| `inverse_demo` | 0.4 | Inverse lithography benchmark |
| `datasets`, `dataset_cli` | 0.5 | Manifest-backed dataset ingestion and design splits |
| `benchmetrics` | 0.5 | Edge-placement and process-variation proxies |
| `budget` | 0.5 | Equal forward-equivalent budget accounting |
| `benchmark_demo` | 0.5 | Equal-budget benchmark on generated fixtures |
| `openilt_adapter` | 0.5 | Opt-in adapter for a local OpenILT checkout |
| `stochastic` | 0.6 | Seeded stochastic imaging and metrology |
| `risk` | 0.6 | Wilson intervals, CVaR, paired bootstrap |
| `stochastic_demo` | 0.6 | Paired Monte Carlo evaluation |
| `learning` | 0.7 | DQN, PPO and tabular controllers (needs PyTorch) |
| `learning_demo` | 0.7 | Training and held-out evaluation |
| `robust` | 0.8 | History-aware, constrained risk-sensitive PPO |
| `robust_demo` | 0.8 | Comparison with fixed, feedback and ridge controllers |
| `science` | 0.9 | Fresh designs, ablations, collapse audit |
| `science_demo` | 0.9 | The 0.9 benchmark |
| `science_audit` | 0.9 | Recomputes 0.9 results from archived records |
| `continuous` | 1.0 | Bounded continuous dose, focus and shift setpoints |
| `release` | 1.0 | Stable API facade and hashed results registry |
| `release_demo` | 1.0 | Continuous-controls feasibility experiment |
| `cli` | 1.0 | The `siliconzero` command |
| `frontend` | 1.0 | Builds the offline viewer from recorded arrays |
| `stochastic_inverse` | 1.1 | Mask optimisation against a sampled noise ensemble |
| `recovery_demo`, `recovery_frontend` | 1.1 | The 1.1 experiment and its viewer data |
| `topology_inverse` | 1.2 | Finer-grid mask optimisation with topology and CD proxies |
| `topology_demo`, `topology_frontend` | 1.2 | The 1.2 experiment and its viewer data |
| `resist` | 1.3 | Acid diffusion, bake and deprotection resist proxy |
| `resist_demo`, `resist_frontend` | 1.3 | The 1.3 experiment and its viewer data |
| `reaction` | 1.4 | Acid-quencher reaction-diffusion resist proxy with temperature-dependent rates |
| `reaction_demo`, `reaction_frontend` | 1.4 | The 1.4 experiment and its viewer data |
| `chemical_adjoint` | 1.5 | Bake temperature ramps, gradients through the resist chemistry, rate fitting |
| `chemical_demo`, `chemical_frontend` | 1.5 | The 1.5 experiment and its viewer data |
| `development` | 1.6 | Per-column resist development and process sensitivities |
| `development_demo`, `development_frontend` | 1.6 | The 1.6 experiment and its viewer data |

## 6. The original plan and where the code differs

The plan is in [docs/research-plan.md](docs/research-plan.md). It describes a pipeline from layout through optics, resist, topography, doping, device simulation and circuit evaluation, with controllers learning across all stages, and a roadmap from MVP 0.0 to 10.

Where the code stands against it:

| Plan | Code today |
|---|---|
| Layout via GDSII/OASIS with technology profiles | GDSII subset only; no OASIS, no technology profiles beyond layer keys |
| Optics → resist → topography → dopants → device → circuit | Optics, a threshold resist, uncalibrated diffusion and reaction-diffusion resist proxies and a 2-D etch proxy only |
| EUV at 13.5 nm as scope A | 193 nm scalar educational optics throughout |
| LithoBench adapter with published baseline reproduction (0.5) | Adapter written and tested on generated fixtures; real data never downloaded |
| OpenILT cross-check | Adapter written; never run against OpenILT |
| RL lithography benchmark with locked holdout (0.6–1.0) | Done on synthetic designs, with a negative result |
| ViennaPS process adapter and cross-stage geometry (MVP 1–2) | Not started. Releases 1.0 to 1.6 instead stayed on lithography: finer controls, better masks and resist proxies |
| Electrical and DRC/LVS gates | Not started |
| Portfolio UI | A local offline viewer of recorded data exists; nothing is deployed |

The plan's hypotheses H1 (feedback beats fixed recipes) and H2–H6 remain open. The 0.9 results do not support H1 in this environment, and no controller has been trained since.

## 7. What is built, simulated, and planned

| Capability | Status | Notes |
|---|---|---|
| Typed two-stage process engine | **Built** | Validated contracts, deterministic replay |
| Coherent scalar imaging | **Built**, uncalibrated | Periodic boundaries, ideal pupil, paraxial defocus |
| Partially coherent imaging (Abbe, SOCS) | **Built**, uncalibrated | Checked against a direct Hopkins sum on small grids |
| Threshold resist | **Simulated** | A single relative threshold |
| Spatially coupled resist | **Simulated** | Diffusion, bake and deprotection with uncalibrated parameters |
| Resist development | **Simulated** | Per-column dissolution rate with uncalibrated parameters, not a 3-D development front |
| Reaction-diffusion resist | **Simulated** | Acid, quencher and bake temperature with uncalibrated parameters |
| Resist rate fitting | **Built** | Run only on data generated by the same model |
| Etch | **Simulated** | One-pixel morphological proxy |
| GDSII import | **Built**, subset | BOUNDARY, SREF, AREF; other records are errors |
| Inverse lithography | **Built** | Analytic adjoints; constraints are grid proxies, not foundry rules |
| Equal-budget benchmarking | **Built** | Counts simulator calls, not time |
| LithoBench ingestion | **Built, never run on real data** | Tested on generated fixtures only |
| OpenILT comparison | **Built, never run** | Needs a trusted local checkout |
| Stochastic process noise | **Simulated** | Seven noise sources, none calibrated |
| Continuous setpoints | **Built** | Used for feasibility search only; no controller uses them |
| Noise-aware mask optimisation | **Built** | A few passes in mild noise, none in stress or out-of-distribution |
| Topology-aware mask optimisation | **Built** | No demonstrated advantage over a matched pixel loss |
| Command line, API facade, results registry | **Built** | Registry is unsigned hashes, a change detector only |
| Offline viewer | **Built** | Replays recorded arrays; not a solver |
| Tabular, DQN, PPO controllers | **Built** | No advantage over tuned fixed recipes shown |
| Risk-sensitive constrained PPO | **Built** | All trained policies collapsed to a single fixed recipe on held-out data |
| Scientific benchmark and audit | **Built** | Synthetic designs only |
| Calibrated resist chemistry, topography, doping | **Planned** | |
| Device and circuit simulation | **Planned** | |
| Calibration against measurements | **Planned** | No data source identified |

What the experiments found, as recorded in [docs/mvp-0.9-report.md](docs/mvp-0.9-report.md):

- Across the mild, stress and out-of-distribution regimes, with 192 held-out scenarios each, **no method had any accepted result**.
- Enumerating all 15 recipes with hindsight, the best IoU seen was 88.69%, below the 0.90 threshold. With these masks and this action space, the threshold could not be reached on the sampled conditions.
- All 15 newly trained neural policies chose one fixed recipe for every held-out scenario. Removing the metrology input changed nothing.
- Optimised masks raised mean IoU over raw target masks but increased the defect count under noise.

The report's own conclusion was to stop adding policy complexity and first widen the physically justified controls and co-optimise mask and recipe. Releases 1.0 to 1.6 did that, and report:

- **1.0, continuous controls** ([report](docs/mvp-1.0-report.md)): 12,096 candidate settings were evaluated with the same fixed masks. None was accepted; the highest IoU was 89.49%.
- **1.1, noise-aware masks** ([report](docs/mvp-1.1-report.md)): a small number of accepted results, all in mild noise and concentrated on very few designs. Every method still fails in the stress and out-of-distribution regimes.
- **1.2, topology-aware masks at 10 nm** ([report](docs/mvp-1.2-report.md)): no accepted results. Against a matched pixel-loss method the differences have confidence intervals that cross zero.
- **1.3, coupled resist** ([report](docs/mvp-1.3-report.md)): no accepted results. The coupled resist keeps defect counts stable as the grid is refined, where the bare threshold model's defect count grows sharply, but its worst-case overlap is lower.
- **1.4, reaction-diffusion resist** ([report](docs/mvp-1.4-report.md)): a few accepted results, all in mild noise: at most 3 of 24 held-out trials for any method. Searching the mask as well as the recipe showed no established benefit.
- **1.5, gradients through the resist** ([report](docs/mvp-1.5-report.md)): at most 2 of 32 held-out trials accepted for any method, all in mild noise, and none once the line-width check is included. Gradient-guided masks did not clearly beat random mask changes: the confidence intervals cross zero.
- **1.6, resist development** ([report](docs/mvp-1.6-report.md)): no accepted results among 480 held-out trials or 1,620 hindsight candidates; the highest IoU was 88.61%. Searching the mask as well as the recipe showed no established benefit: the confidence intervals cross zero.

## 8. Build and try it

Requires Python 3.10 or later. These commands were run on Linux with Python 3.13 and completed successfully; times are from that run.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,learning,gym,interoperability]'

# Full test suite (about 25 s): 499 passed, 1 skipped
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q -rs

# End-to-end demonstration, prints a JSON report (under 1 s)
python -m siliconzero.demo --seed 42

# Tabular Q-learning smoke benchmark (about 7 s)
python -m siliconzero.experiment --episodes 2000 --output /tmp/smoke.json

# Recompute the 0.9 aggregates from the archived trial records (about 4 s)
python -m siliconzero.science_audit

# The unified command (each takes a few seconds)
siliconzero doctor           # installed versions
siliconzero list             # recorded experiment folders
siliconzero verify           # check results/ against the hash registry
siliconzero audit            # recompute the 1.0 summaries from recorded candidates
siliconzero audit-recovery   # same for 1.1
siliconzero audit-topology   # same for 1.2
siliconzero audit-resist     # same for 1.3
siliconzero audit-reaction   # same for 1.4
siliconzero audit-chemical   # same for 1.5
siliconzero audit-development # same for 1.6
siliconzero replay-legacy    # rerun the original benchmark and compare hashes
siliconzero simulate sz09_d000_t0 --dose 1.23 --focus 50 --x 5 --noise mild
```

Install the `learning` extra (PyTorch) to run the full suite: from release 1.2 on, `tests/test_topology_inverse.py` fails to import without it, so the suite errors instead of skipping. To use the viewer, open `frontend/index.html` in a browser. See section 10 for what was checked.

The following also ran successfully, but each **overwrites files under `results/`**, so copy that folder first or expect a dirty working tree:

```sh
python -m siliconzero.layout_demo       # about 1 s
python -m siliconzero.optics_demo       # about 4 s
python -m siliconzero.inverse_demo      # about 6 s
python -m siliconzero.benchmark_demo    # about 4 s
python -m siliconzero.stochastic_demo   # about 19 s
```

`learning_demo`, `robust_demo` and `science_demo` retrain policies, and `siliconzero benchmark`, `recovery`, `topology`, `resist`, `registry` and `frontend` regenerate recorded files. None of these was run for this document; their instructions are in the per-release readmes under `docs/`.

## 9. How it was built

**The rule.** Each release is cumulative: it adds one layer, keeps every earlier capability and test, and ships a report that states what was and was not verified. Negative results are recorded as results. No release claims physical accuracy.

**Prototyping.** The releases were developed as a sequence of MVP snapshots, each archived as a zip with its own readme, report and recorded results.

**Releases.** Test counts were measured for this document by running each snapshot's suite with all optional dependencies installed (Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.15.0, Gymnasium 1.4.0, gdstk 1.0.3). They differ from the counts in the per-release reports, which were recorded in an environment where some optional dependencies could not be installed.

| Release | What it added | Tests passed / skipped | Source |
|---|---|---|---|
| 0.1 | Typed contracts, process engine, topology and process-window checks, Gymnasium adapter | 57 / 0 | `SiliconZero-MVP-0.1.0.zip` |
| 0.2 | GDSII subset reader, physical geometry, rasterisation | 97 / 0 | `SiliconZero-MVP-0.2.0.zip` |
| 0.3 | Partially coherent optics (Abbe, SOCS) | 136 / 0 | `SiliconZero-MVP-0.3.0.zip` |
| 0.4 | Inverse lithography with analytic adjoints | 184 / 0 | `SiliconZero-MVP-0.4.0.zip` |
| 0.5 | Dataset manifests, equal-budget benchmark, OpenILT adapter | 222 / 1 | `SiliconZero-MVP-0.5.0.zip` |
| 0.6 | Stochastic imaging, metrology noise, risk statistics | 274 / 1 | `SiliconZero-MVP-0.6.0.zip` |
| 0.7 | DQN, PPO and tabular controllers | 300 / 1 | `SiliconZero-MVP-0.7.0.zip` |
| 0.8 | Risk-sensitive constrained PPO, domain randomisation, resumable checkpoints | 327 / 1 | `SiliconZero-MVP-0.8.0.zip` |
| 0.9 | Fresh-design benchmark, ablations, policy-collapse and feasibility audits | 350 / 1 | `SiliconZero-MVP-0.9.0.zip` |
| 1.0 | Continuous setpoints, `siliconzero` command, API facade, results registry, offline viewer | 376 / 1 | `SiliconZero-MVP-1.0.0.zip` |
| 1.1 | Noise-aware (sample-average) inverse lithography | 397 / 1 | `SiliconZero-MVP-1.1.0.zip` |
| 1.2 | Topology-sensitive inverse lithography on a finer grid, CD proxy | 418 / 1 | `SiliconZero-MVP-1.2.0.zip` |
| 1.3 | Spatially coupled resist proxy | 436 / 1 | `SiliconZero-MVP-1.3.0.zip` |
| 1.4 | Acid-quencher reaction-diffusion resist, bake temperature, process windows | 455 / 1 | `SiliconZero-MVP-1.4.0.zip` |
| 1.5 | Gradients through the resist chemistry, temperature ramps, rate fitting | 477 / 1 | `SiliconZero-MVP-1.5.0.zip` |
| 1.6 | Per-column resist development, process sensitivities, local uncertainty from synthetic fits | 499 / 1 | `SiliconZero-MVP-1.6.0.zip` |

The 0.1 archive also contains the earlier MVP 0.0.1 foundation ([docs/mvp-0.0.1-readme.md](docs/mvp-0.0.1-readme.md)), which was not archived separately. The one skipped test needs a local OpenILT checkout.

**History recovery.** The git history was rebuilt from those archives: one commit per archive, in version order, each dated from the newest file inside its zip. The archives are cumulative (no later archive removes a file from an earlier one). The commits sit on one branch per version series, `mvp-0.x/lithography-research-platform` and `mvp-1.x/stochastic-inverse-lithography-and-resist`, each merged into `main`. There is no finer-grained history than one commit per release.

## 10. Verification status

Checked for this document with Python 3.13.18. Releases up to 1.3 were checked on Linux. The 1.4 to 1.6 test suites, the hash check, the audits and the legacy replay were run on macOS:

- When each series was merged, the tree on `main` matched that series' last archive file for file, apart from files added in this repository (`LICENSE`, the tagging workflow, `docs/mvp-0.9-readme.md`).
- Every release's test suite passes, with the counts in the table above.
- The test workflow passed on GitHub Actions for the 0.9 state of `main` and the 0.x series branch. For the 1.x state it **fails**: its main job installs no PyTorch and stops at the import error described in section 8. The separate PyTorch job passes.
- The commands in section 8 run and exit successfully. Those not listed above as rerun for 1.6 were last run at 1.3.
- `python -m siliconzero.experiment --episodes 2000` reproduces the shipped `results/smoke.json` byte for byte.
- `python -m siliconzero.science_audit` reports the 0.9 aggregates and policy audit as recomputed exactly from the archived records.
- `siliconzero verify` reports all 306 registered result files as matching their hashes, and the seven `audit` commands report their recorded summaries as verified.
- `siliconzero replay-legacy` reports the original benchmark output as identical to its recorded hash.
- The 1.3 build of `frontend/index.html` loads in Chromium with no page errors. Its controls were not exercised. The 1.6 build was not reopened for this document; its archive records a passing Chromium check.

**Not verified:**

- Any physical accuracy of any model.
- The numbers in the per-release reports, beyond the two reproductions above. Re-running the other demos produced output files that differ from the shipped ones at least in recorded package versions; the numerical differences were not analysed.
- The training and mask-fitting runs behind the 0.7 to 1.6 results. They were not repeated; the audits recompute summaries from recorded data, they do not rerun the physics.
- The non-peer-reviewed manuscript draft in `docs/research-manuscript.md`.
- The LithoBench and OpenILT paths against real data or code.
- Behaviour on Windows, on macOS beyond the 1.4 to 1.6 checks above, or on Python 3.10–3.12 outside CI.

## 11. Roadmap

From the reports and the research plan:

1. Validate geometry and optics against an independent solver.
2. Run the LithoBench and OpenILT adapters against the real data and code.
3. Calibrate the resist and etch models against published or measured data.
4. Return to learned control only once some method can meet the acceptance rule outside mild noise.
5. Topography, device and circuit simulation, as laid out in the plan's MVP 1–10 table.

None of these has a date.

## 12. Further reading

- [docs/research-plan.md](docs/research-plan.md): problem definition, hypotheses, protocol, roadmap and risk register.
- [docs/sources.md](docs/sources.md): the literature and project survey behind the plan.
- [docs/mvp-0.9-report.md](docs/mvp-0.9-report.md): the scientific benchmark, with full tables.
- [docs/research-manuscript.md](docs/research-manuscript.md): a manuscript draft, not peer reviewed.
- Reports: [1.0](docs/mvp-1.0-report.md), [1.1](docs/mvp-1.1-report.md), [1.2](docs/mvp-1.2-report.md), [1.3](docs/mvp-1.3-report.md), [1.4](docs/mvp-1.4-report.md), [1.5](docs/mvp-1.5-report.md), [1.6](docs/mvp-1.6-report.md), [0.1](docs/mvp-0.1-report.md), [0.2](docs/mvp-0.2-report.md), [0.3](docs/mvp-0.3-report.md), [0.4](docs/mvp-0.4-report.md), [0.5](docs/mvp-0.5-report.md), [0.6](docs/mvp-0.6-report.md), [0.7](docs/mvp-0.7-report.md), [0.8](docs/mvp-0.8-report.md).
- Original per-release readmes, unchanged: [0.0.1](docs/mvp-0.0.1-readme.md), [0.1](docs/mvp-0.1-readme.md), [0.2](docs/mvp-0.2-readme.md), [0.3](docs/mvp-0.3-readme.md), [0.4](docs/mvp-0.4-readme.md), [0.5](docs/mvp-0.5-readme.md), [0.6](docs/mvp-0.6-readme.md), [0.7](docs/mvp-0.7-readme.md), [0.8](docs/mvp-0.8-readme.md), [0.9](docs/mvp-0.9-readme.md), and the cumulative 1.x readme as shipped with [1.3](docs/mvp-1.3-readme.md), [1.5](docs/mvp-1.5-readme.md) and [1.6](docs/mvp-1.6-readme.md). Paths inside them are written relative to the repository root.

## 13. License

MIT. See [LICENSE](LICENSE). Third-party tools and datasets named in the docs keep their own licenses; none of their files are included here.
