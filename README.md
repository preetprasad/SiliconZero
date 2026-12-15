# SiliconZero

**A small, uncalibrated research simulator for studying how a controller should choose chip-fabrication settings when the process is noisy.**

SiliconZero simulates a simplified two-step chip patterning process (expose a pattern with light, then etch it) and asks a narrow research question: given a target shape and a process that drifts and jitters, which exposure and etch settings give the best printed result, and does a learned controller that reacts to measurements do better than a fixed recipe? The repository contains the simulator, the optimisation and learning methods, the experiments that were run, and the recorded results.

> **Status: research software, not a manufacturing tool.** Every model here is an uncalibrated proxy. Nothing has been validated against a real scanner, a real wafer, a foundry process or an external dataset. No result in this repository is a yield estimate or a manufacturing recipe. The headline finding so far is negative: on fresh held-out designs, no method reached the acceptance threshold and no learned controller showed an advantage over a fixed recipe (see [section 7](#7-what-is-built-simulated-and-planned)).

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

- **Not calibrated.** Dose and resist threshold are relative numbers. There is no photoresist chemistry, no material thickness, no plasma etch model.
- **Not EUV, not a scanner model.** The optics are scalar, thin-mask, 193 nm, on a 64×64 grid of 20 nm pixels by default. There are no vector effects, no mask 3-D effects and no real pupil aberrations beyond paraxial defocus.
- **No electrical simulation.** Checks are geometric: overlap with the target and connected-component counts. There is no device physics, DRC, LVS or SPICE.
- **Two decisions per episode.** One exposure dose from five values and one etch bias from three (15 recipes in total). The action space is deliberately tiny.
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

## 4. How it works end to end

One concrete path, as run by `python -m siliconzero.demo --seed 42`:

1. `synthetic_scenario(42)` generates a 64×64 target pattern and a hidden disturbance (focus error in nm and a dose multiplier).
2. `ProcessEngine.reset` computes the aerial image of the target through the reference optics at the hidden focus.
3. The controller submits `ExposureAction(4)`, the highest of five relative doses. The resist opens where dose × intensity ≥ threshold. The observation now includes a coarse bin of opened area relative to target area.
4. The controller submits `EtchAction(1)`, a one-pixel grow. The episode ends and the reward is the IoU of the final shape against the target.
5. The demo then reports geometry metrics, component topology, a 5×5 focus/dose process-window sweep, and a provenance record with the model id, configuration and package versions.

Every later layer swaps one part of this path: a layout-derived target instead of a generated one, a partially coherent or stochastic imaging backend instead of the reference one, an optimised mask instead of the raw target, or a learned policy instead of the two hard-coded actions.

## 5. Architecture and code map

```
 experiments   science_demo  robust_demo  learning_demo  stochastic_demo  benchmark_demo
               inverse_demo  optics_demo  layout_demo    demo  experiment
 ─────────────────────────────────────────────────────────────────────────────────────
 control       experiment (tabular)   learning (DQN, PPO)   robust (risk PPO)   science
 evaluation    verification   risk   benchmetrics   budget   provenance
 mask design   inverse
 physics       physics (coherent)   optics (partial coherence)   stochastic
 layout/data   geometry   gds   datasets   sampling   openilt_adapter
 contracts     contracts   core (ProcessEngine)   gym_env
```

Repository layout:

| Path | Contents |
|---|---|
| `siliconzero/` | The package: 32 modules, about 3,000 lines |
| `tests/` | 13 test modules |
| `docs/` | Per-release readmes and reports, the research plan and the source register |
| `results/` | Recorded outputs of each release's experiments, including masks and policy checkpoints (about 19 MB) |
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

## 6. The original plan and where the code differs

The plan is in [docs/research-plan.md](docs/research-plan.md). It describes a pipeline from layout through optics, resist, topography, doping, device simulation and circuit evaluation, with controllers learning across all stages, and a roadmap from MVP 0.0 to 10.

Where the code stands against it:

| Plan | Code today |
|---|---|
| Layout via GDSII/OASIS with technology profiles | GDSII subset only; no OASIS, no technology profiles beyond layer keys |
| Optics → resist → topography → dopants → device → circuit | Optics, threshold resist and a 2-D etch proxy only |
| EUV at 13.5 nm as scope A | 193 nm scalar educational optics throughout |
| LithoBench adapter with published baseline reproduction (0.5) | Adapter written and tested on generated fixtures; real data never downloaded |
| OpenILT cross-check | Adapter written; never run against OpenILT |
| RL lithography benchmark with locked holdout (0.6–1.0) | Done on synthetic designs, with a negative result |
| Electrical and DRC/LVS gates | Not started |
| Portfolio UI | Not started |

The plan's hypotheses H1 (feedback beats fixed recipes) and H2–H6 remain open. The 0.9 results do not support H1 in this environment.

## 7. What is built, simulated, and planned

| Capability | Status | Notes |
|---|---|---|
| Typed two-stage process engine | **Built** | Validated contracts, deterministic replay |
| Coherent scalar imaging | **Built**, uncalibrated | Periodic boundaries, ideal pupil, paraxial defocus |
| Partially coherent imaging (Abbe, SOCS) | **Built**, uncalibrated | Checked against a direct Hopkins sum on small grids |
| Threshold resist | **Simulated** | A single relative threshold |
| Etch | **Simulated** | One-pixel morphological proxy |
| GDSII import | **Built**, subset | BOUNDARY, SREF, AREF; other records are errors |
| Inverse lithography | **Built** | Analytic adjoints; constraints are grid proxies, not foundry rules |
| Equal-budget benchmarking | **Built** | Counts simulator calls, not time |
| LithoBench ingestion | **Built, never run on real data** | Tested on generated fixtures only |
| OpenILT comparison | **Built, never run** | Needs a trusted local checkout |
| Stochastic process noise | **Simulated** | Seven noise sources, none calibrated |
| Tabular, DQN, PPO controllers | **Built** | No advantage over tuned fixed recipes shown |
| Risk-sensitive constrained PPO | **Built** | All trained policies collapsed to a single fixed recipe on held-out data |
| Scientific benchmark and audit | **Built** | Synthetic designs only |
| Resist chemistry, topography, doping | **Planned** | |
| Device and circuit simulation | **Planned** | |
| Calibration against measurements | **Planned** | No data source identified |

What the experiments found, as recorded in [docs/mvp-0.9-report.md](docs/mvp-0.9-report.md):

- Across the mild, stress and out-of-distribution regimes, with 192 held-out scenarios each, **no method had any accepted result**.
- Enumerating all 15 recipes with hindsight, the best IoU seen was 88.69%, below the 0.90 threshold. With these masks and this action space, the threshold could not be reached on the sampled conditions.
- All 15 newly trained neural policies chose one fixed recipe for every held-out scenario. Removing the metrology input changed nothing.
- Optimised masks raised mean IoU over raw target masks but increased the defect count under noise.

The report's own conclusion is to stop adding policy complexity and first widen the physically justified controls and co-optimise mask and recipe.

## 8. Build and try it

Requires Python 3.10 or later. These commands were run on Linux with Python 3.13 and completed successfully; times are from that run.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,learning,gym,interoperability]'

# Full test suite (about 15 s): 350 passed, 1 skipped
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q -rs

# End-to-end demonstration, prints a JSON report (under 1 s)
python -m siliconzero.demo --seed 42

# Tabular Q-learning smoke benchmark (about 7 s)
python -m siliconzero.experiment --episodes 2000 --output /tmp/smoke.json

# Recompute the 0.9 aggregates from the archived trial records (about 4 s)
python -m siliconzero.science_audit
```

The extras are optional. Without `learning` (PyTorch) the suite gives 274 passed, 4 skipped.

The following also ran successfully, but each **overwrites files under `results/`**, so copy that folder first or expect a dirty working tree:

```sh
python -m siliconzero.layout_demo       # about 1 s
python -m siliconzero.optics_demo       # about 4 s
python -m siliconzero.inverse_demo      # about 6 s
python -m siliconzero.benchmark_demo    # about 4 s
python -m siliconzero.stochastic_demo   # about 19 s
```

`learning_demo`, `robust_demo` and `science_demo` retrain policies and were not run for this document; their instructions are in the per-release readmes under `docs/`.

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

The 0.1 archive also contains the earlier MVP 0.0.1 foundation ([docs/mvp-0.0.1-readme.md](docs/mvp-0.0.1-readme.md)), which was not archived separately. The one skipped test needs a local OpenILT checkout.

**History recovery.** The git history was rebuilt from those archives: one commit per archive, in version order, each dated from the newest file inside its zip. The archives are cumulative (no later archive removes a file from an earlier one). The commits sit on the branch `mvp-0.x/lithography-research-platform`, merged into `main`. There is no finer-grained history than one commit per release.

## 10. Verification status

Checked for this document, on Linux with Python 3.13.18:

- The final tree on `main` matched the 0.9.0 archive file for file when the history was built.
- Every release's test suite passes, with the counts in the table above.
- The same test workflow passed on GitHub Actions for `main` and the series branch.
- The commands in section 8 run and exit successfully.
- `python -m siliconzero.experiment --episodes 2000` reproduces the shipped `results/smoke.json` byte for byte.
- `python -m siliconzero.science_audit` reports the 0.9 aggregates and policy audit as recomputed exactly from the archived records.

**Not verified:**

- Any physical accuracy of any model.
- The numbers in the per-release reports, beyond the two reproductions above. Re-running the other demos produced output files that differ from the shipped ones at least in recorded package versions; the numerical differences were not analysed.
- The training runs behind the 0.7, 0.8 and 0.9 results. They were not repeated.
- The reports' claim that the 6,000-episode legacy benchmark is byte-identical across releases.
- The LithoBench and OpenILT paths against real data or code.
- Behaviour on Windows or macOS, or on Python 3.10–3.12 outside CI.

## 11. Roadmap

From the 0.9 report's decision and the research plan:

1. Widen the process controls with physically justified parameters, and co-optimise mask and recipe, before adding policy complexity.
2. Validate geometry and optics against an independent solver.
3. Run the LithoBench and OpenILT adapters against the real data and code.
4. Calibrated resist and etch models, then topography, device and circuit simulation, as laid out in the plan's MVP 1–10 table.

None of these has a date.

## 12. Further reading

- [docs/research-plan.md](docs/research-plan.md): problem definition, hypotheses, protocol, roadmap and risk register.
- [docs/sources.md](docs/sources.md): the literature and project survey behind the plan.
- [docs/mvp-0.9-report.md](docs/mvp-0.9-report.md): the scientific benchmark, with full tables.
- Reports: [0.1](docs/mvp-0.1-report.md), [0.2](docs/mvp-0.2-report.md), [0.3](docs/mvp-0.3-report.md), [0.4](docs/mvp-0.4-report.md), [0.5](docs/mvp-0.5-report.md), [0.6](docs/mvp-0.6-report.md), [0.7](docs/mvp-0.7-report.md), [0.8](docs/mvp-0.8-report.md).
- Original per-release readmes, unchanged: [0.0.1](docs/mvp-0.0.1-readme.md), [0.1](docs/mvp-0.1-readme.md), [0.2](docs/mvp-0.2-readme.md), [0.3](docs/mvp-0.3-readme.md), [0.4](docs/mvp-0.4-readme.md), [0.5](docs/mvp-0.5-readme.md), [0.6](docs/mvp-0.6-readme.md), [0.7](docs/mvp-0.7-readme.md), [0.8](docs/mvp-0.8-readme.md), [0.9](docs/mvp-0.9-readme.md). Paths inside them are written relative to the repository root.

## 13. License

MIT. See [LICENSE](LICENSE). Third-party tools and datasets named in the docs keep their own licenses; none of their files are included here.
