# SiliconZero MVP 0.6.0 — stochastic fabrication and risk evaluation

## Scope and release status

Cumulative implementation from the exact MVP 0.5.0 archive. No inherited implementation modules changed except the version identifier. 270 executable tests pass; three optional modules/tests skipped (three Gymnasium cases, one gdstk case, one OpenILT case). Actual LithoBench data and OpenILT kernels/checkouts unavailable. Original 6,000-episode benchmark reproduced byte-for-byte. No remote repository or website modified. No new RL policy trained.

## Physical model and scientific contracts

The inherited 193 nm, NA 0.75, 20 nm pixel scalar optical model remains unchanged. For each trial draw global focus F ~ Normal(0, sigma_F²), relative dose D = exp(sigma_D Z - sigma_D²/2), and independent overlay x,y ~ Normal(0, sigma_O²). Overlay is bilinear translation of aerial intensity relative to fixed target, in nm with row=y/column=x; zero outside the finite image by default, periodic optional. Not physical multilayer overlay. A global disturbance enters the inherited engine once, avoiding double multiplication of dose.

Generate two independent Gaussian random fields with wrapped Gaussian smoothing of IID standard-normal white noise. Kernel sigma in nm converted to pixels; normalize by the discrete kernel L2 norm, giving unit ensemble marginal variance on a periodic finite lattice. No per-realization centering. Kernel sigma is not the correlation-function length; the field wraps even when the image overlay uses zero boundaries. Mean-one lognormal multipliers are exp(sigma Z - sigma²/2). Local exposure E = I_shifted * nominal dose * global dose * spatial dose multiplier. Draw N ~ Poisson(P E), independently per pixel given E, and estimate E_hat=N/P. P is a dimensionless effective count per unit relative exposure; not physical photon fluence or resist absorption. Disabled shot noise passes E through exactly. Opening = E_hat >= nominal resist threshold * local threshold multiplier. This threshold proxy can induce boundary roughness; it is not acid diffusion, chemistry, development kinetics or a calibrated EUV model. Etch remains inherited signed lateral morphology.

Six named RNG streams (global, dose field, threshold field, photons, metrology, overlay) derived from seed and fixed spawn keys. Trial seeds derived from master seed, layout index and trial index. Frozen realization stores immutable positive fields and hashes, disturbance and overlay. Same configuration, seed and software versions reproduce the same arrays. Cross-version bitwise reproducibility not promised. Across methods the same seeds pair global/field/overlay/metrology samples; Poisson random numbers depend on rate and generator consumption, so not exact common uniform variates for each pixel. Same mask and dose yield identical physical openings even under changed metrology noise.

Area metrology: observed ratio = max(0, true opening/target pixel-count ratio + Normal(0,sigma_m²)), sampled once per trial, encoded via inherited area bins. Measurement uncertainty does not alter physical printing unless a controller reacts. Only `Observation` should enter policy; privileged research API and results must not be passed to an agent. Feedback rule chosen in advance: dilation for area bin <=1, erosion for bin >=5, otherwise no bias. Exposure always 1.6, no policy training.

Straight-edge roughness: for a supplied single vertical line ROI, extract left or right per-row edge coordinates for rows with exactly one contiguous run not touching side boundaries. Exclude and count invalid rows. RMS around fitted straight line (or mean if requested), report RMS and 3*RMS; fewer than three valid rows -> undefined. This is a raster proxy, not general 2D LER or subpixel metrology. Exclusion may bias roughness downward when severe defects occur. A 20 nm raster cannot resolve subpixel shape variations.

## Monte Carlo methodology

Inherited synthetic manifest reverified; mask SHA-256 and target arrays checked against MVP 0.5. Four fixed test tiles from two original synthetic design groups, each with 128 trials per method per regime. Same 128 seeds within each tile across methods and regimes. 512 trials per method per regime, 3 methods x 2 regimes = 3,072 core runs. Extra 1,024 ablation trials (8 configurations x 128 on one tile), 512 straight-line trials (4 x 128), eight exact no-noise checks. 4,616 fabrication rollouts total, including repeated scenarios and deterministic checks, not 4,616 independent wafers. Master seed 60601; quadrupole illumination sigma 0.7, angle 45°, except coherent straight-line experiment. Dose 1.6. No optimisation performed on this test set in this release; masks reused from prior per-tile optimisation, not an unseen-design policy-generalisation test.

| Parameter | Mild | Stress |
|---|---:|---:|
| Focus standard deviation (nm) | 40 | 85 |
| Global dose log-SD | .035 | .08 |
| Overlay SD per axis (nm) | 4 | 10 |
| Spatial dose log-SD | .025 | .06 |
| Threshold log-SD | .025 | .07 |
| Effective photons per unit | 400 | 100 |
| Metrology ratio SD | .025 | .06 |
| Dose / threshold kernel sigma (nm) | 80 / 40 | 80 / 40 |

All parameters are illustrative and uncalibrated. Acceptance: IoU >= .90 AND zero inherited component discrepancies. Wilson 95% intervals per layout (conditional on simulated IID draws); no pooling heterogeneous layouts into a single binomial CI. Report empirical acceptance, mean IoU, worst IoU, 5th percentile and lower-tail CVaR (mean worst 10% with fractional order statistic mass). Aggregates are equal means of per-layout statistics (two tiles per design). Paired stratified bootstrap (2,000 resamples, seed 60601) within fixed layouts for mean IoU / acceptance deltas; no new-design uncertainty or model discrepancy covered. Rare-event bootstrap may degenerate to [0,0]; not evidence of exact equality. No multiplicity adjustment or confirmatory claims.

## Results

| Regime | Method | Mean IoU | Mean lower 10% CVaR | Worst IoU | Accepted |
|---|---|---:|---:|---:|---:|
| Mild | Initial fixed | 73.74% | 71.83% | 68.97% | 0/512 |
| Mild | Adam fixed | 86.41% | 83.38% | 77.20% | 9/512 |
| Mild | Adam feedback | 86.37% | 83.08% | 73.05% | 9/512 |
| Stress | Initial fixed | 71.48% | 67.14% | 63.72% | 0/512 |
| Stress | Adam fixed | 78.99% | 71.45% | 59.89% | 0/512 |
| Stress | Adam feedback | 78.55% | 70.78% | 59.89% | 0/512 |

Adam fixed vs initial mean IoU paired improvement: mild +12.67 percentage points (95% bootstrap interval +12.52 to +12.82), stress +7.51 pp (+7.18 to +7.82). Under stress the improved mean and CVaR coexist with a worse observed minimum. Feedback rule fails to improve acceptance and lowers mean and tail IoU. It changes etch actions on 2/512 mild and 72/512 stress trials; not a tuned or learned controller. Mild Adam acceptance 9/512 (1.76%), all nine from synthetic_d03_t1, whose 9/128 (7.03%) Wilson interval is 3.74%–12.82%. Zero successes on any other individual tile: Wilson 0–2.91% at n=128. These are simulated geometric acceptance, not actual manufacturing yield or electrical pass rates.

### One-factor ablation, synthetic_d03_t0 (Adam mask)

| Disturbance | Mean IoU | Lower 10% CVaR | Accepted /128 |
|---|---:|---:|---:|
| Quiet | 90.60% | 90.60% | 0 |
| Focus | 90.57% | 90.12% | 0 |
| Global dose | 89.33% | 85.38% | 7 |
| Overlay | 85.88% | 77.66% | 0 |
| Spatial dose | 90.08% | 88.49% | 11 |
| Threshold | 89.86% | 88.51% | 6 |
| Shot | 86.54% | 85.19% | 0 |
| All stress | 81.63% | 75.25% | 0 |

The quiet layout has nominal geometric IoU >90% but topology fails. Some perturbations can incidentally repair the topology and pass joint constraints. Overlay and shot noise are damaging in this chosen model and tile, but the ranking depends on the arbitrary noise scales. One-at-a-time effects are not additive; no interaction decomposition or causal physical attribution claimed.

### Straight-edge experiment and distribution verification

128 trials each: quiet 3*RMS effectively 0 nm; threshold-only (log-SD .15) 2.72 nm; shot-only (P=40) 24.53 nm; both 27.59 nm. Mean excluded rows respectively 0, 0, 0.90, 0.77 out of 48. All 128 trials per group had at least three valid rows. Aggregate roughness can be below pixel pitch due to averaging; no subpixel position reconstruction. No physical LER calibration.

Independent numerical sampling checks: 160,000 Poisson exposure samples at E=.5, P=100 had mean .500149 and variance .00500191 versus theoretical .5 and .005. 128 fields on 32x32 at sigma=80 nm, pitch=20 nm: ensemble mean -.0542, variance .98590, adjacent correlation .98457, eight-pixel lag .37588. These checks validate the random model, not physical fidelity.

## Verification, reproducibility and limitations

`python -m pytest -q -rs` produced 270 passed, 3 skipped. New cases cover config validation, independent streams, exact replay, immutable arrays, correlation/variance, Poisson moments, signed overlay and boundaries, no-noise identity, metrology isolation, observation consistency, raster LER, Wilson interval limits, fractional CVaR and stratified bootstrap. Legacy benchmark replay exactly matches archived MVP 0.5. Real Gymnasium and gdstk install attempts failed: no matching distribution. OpenILT and LithoBench Git remote queries failed DNS; Google Drive archive host DNS failed. No external test fakes. Inherited OpenILT adapter and dataset CLI are unchanged. Actual integrations must be executed with trusted upstream assets in a connected environment.

Reproduce from root: `OPENBLAS_NUM_THREADS=1 python -m siliconzero.stochastic_demo`; `python -m siliconzero.experiment --episodes 2000 --output results/mvp06/legacy-replay.json`. `stochastic.json` contains all trial seeds, parameters, output metrics, raw observed/true metrology, topology and confidence intervals. `stochastic.npz` contains sample0 output rasters and line examples. JSON is finite, no fabricated external scores. Seeded draws are replayable under the recorded software. The optional `--trials` changes sample size; no guarantee of calibrated distributions or physical performance.

Next MVP 0.7: deep RL policies with stochastic train/validation/test seed namespaces, independent layouts, PPO/SAC if dependencies allow, discrete action handling, observation/reward audit, comparable training/evaluation budgets and comparison against existing fixed and numerical baselines. Explicitly distinguish actual RL training from integration scaffolding.
