# SiliconZero 1.0.0 — release engineering and feasibility report

Status: first packaged research release candidate, locally verified; not publicly deployed. Based on the exact MVP 0.9.0 archive. No remote repository or site was changed. The simulator is an uncalibrated, scalar 193 nm computational lithography research model, not an EUV tool or a full-chip manufacturing simulator.

## Release deliverables

- `siliconzero.release`: unified facade for simulation, archive samples, geometry/optics imports, registry, dependency diagnostics, legacy replay, independent summary and candidate selection audit.
- `siliconzero.continuous`: bounded relative dose, focus offset and x/y image registration setpoints; discrete raster etch retained. Cache keyed by actual focus; named random streams and global dose convention preserved.
- `siliconzero.cli`: installed `siliconzero` command and `python -m siliconzero.cli`, with doctor, list, registry, verify, simulate, benchmark, audit, replay-legacy, frontend.
- `frontend/index.html`: offline interactive research lab using actual recorded arrays; 16 layouts, three noise regimes, two deployable controllers, six raster panels, benchmark selector and 26 archived policy audits. No solver runs in the browser; the CLI runs new simulations.
- `docs/research-manuscript.md`: draft manuscript with quantitative results, methodological limitations, citations and reproducibility instructions.
- `results/mvp10`: all 12,096 diagnostic candidate outcomes, chosen results, summaries, real recorded image arrays, logs, browser checks, replay and tests.

## Continuous-control experiment

Dose, focus and overlay are actual lithography control categories (see reference list in manuscript), but these bounds are illustrative. Dose is relative, in [0.65, 1.6]; focus offset in [-120,120] nm; x/y shifts each in [-20,20] nm. Commands add to true focus and alignment disturbances, not replace them. Exposure is intensity times commanded dose times the inherited global dose multiplier and spatial field. The threshold and Poisson exposure proxies are identical to the inherited stochastic backend. Etch is -1/0/+1 pixels (20 nm grid); no subpixel etching or actual plasma physics is claimed.

Three nested candidate sets: original five dose setpoints, augmented by nine equally spaced dose values (deduplicated to 12 total); append 16 scrambled Sobol four-dimensional points (seed 1001) for 28 exposures per scenario. Evaluate all three etch actions for each. The finite nested sets guarantee nondecreasing best IoU by construction. They do not prove a global continuous optimum. The hindsight selector has access to realised outputs and is nondeployable. The acceptance-prioritised choice is recorded separately from the best-IoU recipe.

Test designs: all 16 archived MVP09 test tiles from 8 design groups, three fresh seeds per tile per regime (144 scenarios), drawn using SeedSequence([100906, tile_index, trial_index]); same seeds across regimes and controls, so not all scenarios are independent. Reused test designs make the new study exploratory, not fresh-design validation. Existing masks remain fixed. Photon draws reuse a seed but are rate-dependent; there is no assumption of identical photon samples under different actions. No new training. Nominal planner uses quiet-model utility IoU - 0.18*indicator(defects>0) + 0.2*acceptance, evaluated once per layout (28 exposures, 84 recipes) without actual disturbances. Fixed Adam uses 1.6, zero corrections, neutral etch.

Work: 4,032 diagnostic exposure evaluations and 12,096 resulting recipes; 448 nominal planning exposures and 1,344 recipes; 288 deployment exposures and recipes. Total 4,768 exposure evaluations and 13,728 recipe assessments (FFT caching and reuse across etch variants; not equal compute comparisons). The first run was repeated to retain all candidates and full precision images. There are 720 selected/realised rows in the main report. The audit verifies counts, nested candidate ordering, strict acceptance logic, selected candidate identity, monotonicity and exact summary recomputation.

| Method | Mild mean IoU | Stress mean IoU | OOD mean IoU | OOD pooled CVaR10 | OOD mean defects |
|---|---:|---:|---:|---:|---:|
| Legacy hindsight | 75.91% | 70.01% | 66.81% | 45.97% | 7.96 |
| Dose hindsight | 76.26% | 70.60% | 67.38% | 47.15% | 7.06 |
| Joint hindsight | 76.40% | 71.91% | 69.25% | 47.33% | 6.56 |
| Fixed Adam | 75.90% | 69.34% | 64.85% | 42.61% | 18.25 |
| Nominal planner | 74.32% | 67.99% | 63.50% | 42.61% | 15.67 |

Every method had zero accepted scenarios. The largest observed IoU in the expanded sampled set was 89.49% (mild), 85.33% (stress) and 83.53% (OOD). The OOD mean best-IoU gain over the nested legacy set is 2.44 percentage points; by construction it is a hindsight opportunity, not a policy gain. Nominal planning reduces mean defects relative to fixed Adam in OOD but loses 1.35 pp in mean IoU. Pooled CVaR10 in this release is the fractional empirical lower 10% across all 48 tile/trial outcomes per regime; earlier MVP09 reported mean within-tile CVaR, so these statistics are not directly comparable. Only three trials per tile, no generalisation CI claimed.

## Verification

- Baseline: 346 passed, 3 skipped. Final: 372 passed, 3 skipped. The new 26 tests include exact discrete-equivalence comparisons over 45 recipes spanning three noise settings, focus/registration cancellation, deterministic replay, nested candidates, registry corruption/missing/unregistered file detection, safe paths, CLI, and candidate audit tampering.
- Original 6,000-episode Q-learning experiment replay is byte-identical to archived MVP09. New audit verifies all 12,096 candidate rows and 720 selected rows; no new RL training was run.
- Chromium via Playwright loaded the generated HTML content (file URL blocked by runtime administrator), exercised selectors, inspected six canvases, five benchmark rows, 15 recipe cells, 26 policy options and mobile overflow. Zero page errors/network requests. This is a local browser smoke test, not cross-browser or accessibility certification. Desktop/mobile screenshots are included. The aerial display uses 8-bit quantisation clipped to [0,2]; raw JSON retains actual values.
- Registry is local SHA-256 integrity, not a signed provenance or authenticity guarantee. Rebuilding it changes the trusted snapshot. It covers `results/mvp01`–`mvp10`; root-level initial artifacts are covered by cumulative ZIP integrity. No version control commit or license has been assumed.
- Gymnasium/gdstk installation retries failed (no distributions in runtime); GitHub and dataset host DNS failed. No upstream data/kernels available. Three skipped entries (five optional test cases from earlier releases). See dependency logs. No external validation fabricated.

## Release and next research gates

Before any further RL scaling, test better per-target masks under stochastic objectives, increase spatial resolution with convergence checks, expand physically calibrated continuous actions and introduce a meaningful multi-stage horizon. The observed failure is conditional on the fixed masks, sampled controls and model; it is not a proof of impossibility. Independently acquire LithoBench/OpenILT and validate canonical metrics; calibrate against actual measurements if available. A future process simulator should model deposition, material stacks, etching depth and electrical devices independently of the optical proxy. Add packaging/CI on target platforms, license decision, and independent manuscript review before public publication.
