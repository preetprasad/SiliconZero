# SiliconZero 0.8.0 — engineering and experiment report

## Release scope

This cumulative release adds constrained risk-sensitive categorical PPO, a 217-dimensional history-aware observation, domain randomisation, a matched curriculum ablation, complete episode-boundary checkpoint/resume for the new trainer, and a fitted conventional spatial controller. The inherited two-stage physics and action space are unchanged. The new sensor is an uncalibrated proxy for low-resolution optical metrology, not a claim of actual scanner capability. All data are synthetic.

## Methods

- Policy input: inherited 25 one-hot features + three 8×8 channels (public target, public mask, last noisy resist measurement). Target/mask channels are exact block averages of known design inputs. Sensor: Gaussian PSF (sigma 1.5 pixels nominal, 30 nm), 8×8 block averages (160 nm pitch), additive Gaussian read noise followed by clipping. The stage-zero sensor channel is zero. After exposure the noisy snapshot and previous action are retained. The policy never receives the true opening, final pattern, seed or noise parameters. This is explicit finite history, not a recurrent network. Sensor noise has an independent RNG stream and cannot alter physics unless the controller changes its action.
- PPO: 217→64→48 tanh MLP, categorical head with valid-action masks and scalar critic, Adam lr 0.001, 32 episodes/batch, four epochs, clip 0.2, entropy 0.01, value loss 0.5, gradient clipping 1.0. For a two-step terminal-reward problem both actions receive the same terminal return, with separate value baselines. Greedy evaluation, no test-time learning.
- Objective: (1−w) E[X] + w CVaRα(X) − λ₁(E[C₁]−0.2) − λ₂(E[C₂]−0.5), where X=IoU, C₁=indicator(any topology discrepancy), C₂=indicator(joint rejection). α=0.2, w=0.35. For each on-policy batch, q is the empirical lower alpha quantile and the score-function utility uses q−max(q−X,0)/α; q is fixed during PPO updates. The batch utility mean matches fractional lower-tail CVaR in the absence of other terms. Project dual ascent with learning rate 0.08 and cap 2, starting at 0.05. Constraints are aspirational; this heuristic does not provide CPO guarantees or a feasible-policy guarantee. Evaluation CVaR is the lower 10%, averaged per fixed layout, not the same alpha as training.
- Curriculum: first 96 episodes quiet physical conditions (sensor noise retained), next 96 mild, last 192 randomised. The no-curriculum variant randomises all 384. All variants consume the same schedule RNG draws, so layout draws, episode seed derivation, and final-half domain schedules match for each training seed. Domain parameters vary independently and photon count scale is log-uniform [80,500]. Noise scales range 0.8×mild to 1.2×stress; correlation lengths and sensor blur/read noise vary too. OOD case intentionally exceeds several range limits. No calibration or distributional coverage guarantee.
- Checkpoint: model, optimiser, local torch generator, NumPy minibatch and schedule RNG state, dual variables, pending rollout records, counters, training trace, planned horizon and ordered data fingerprints. Atomic replacement; weights-only loading. Exact continuation is checked against uninterrupted training at an episode boundary within a partial batch. All nine benchmark jobs save and resume at episode 193. Existing MVP07 inference checkpoints are unchanged, not retroactively resumable. Exact continuation is restricted to identical inputs/configuration/software stack; not mid-transition.
- Baselines: initial/fixed Adam, previous noisy-area feedback, exhaustive validation-selected fixed recipe (15 options), ridge controller using coarse observable feature summaries and per-etch utility regression. Ridge trains on 1,440 extra enumerated training simulations (12 tiles × 8 random domains × 5 exposure actions × 3 etch actions); dose chosen on validation among 5. Validation selection utility is mean IoU −0.18×topology-failure rate +0.2×acceptance rate. This is not an equal-compute comparison. Archived MVP07 PPO policies are loaded unmodified. The history-PPO control uses the old reward and the same new network/domain curriculum.

## Protocol

Train 12 synthetic tiles (6 designs), validation 4 tiles (2 designs), test 4 tiles (2 designs), same split as MVP05–07. No test tiles used in new policy optimisation or baseline fitting. New seed namespaces 801–804 are checked against inherited test seeds. The designs and Adam masks are reused from previous research releases and are not pristine independent validation. Mask optimisation is per layout, including test masks, and not end-to-end RL. Three variants, seeds 81/82/83, 384 episodes each: 3,456 episodes, 6,912 transitions, 48 PPO updates per run (432 total). Every new seed is reported. Baseline validation uses 6 trials/tile for mild/stress. Held-out evaluation uses 24 trials per tile and each of mild, stress, OOD regimes; 17 policies × 4 tiles × 3 regimes × 24 trials = 4,896 rollouts. Matched scenario seeds across policies, but rate-dependent Poisson samples need not be identical. All trials and summaries are in robust.json.

## Results

| Method | Regime | Mean IoU | Lower 10% CVaR | Mean defects | Topology-free | Accepted |
|---|---|---:|---:|---:|---:|---:|
| initial-fixed | mild | 73.83% | 72.11% | 0.521 | 51.04% | 0/96 |
| initial-fixed | stress | 71.69% | 68.16% | 3.323 | 4.17% | 0/96 |
| initial-fixed | ood | 69.71% | 65.24% | 7.333 | 1.04% | 0/96 |
| adam-fixed | mild | 86.51% | 84.11% | 1.438 | 34.38% | 1/96 |
| adam-fixed | stress | 79.27% | 73.97% | 6.927 | 1.04% | 0/96 |
| adam-fixed | ood | 74.59% | 67.41% | 13.563 | 0.00% | 0/96 |
| validation-fixed | mild | 81.52% | 79.55% | 0.146 | 85.42% | 0/96 |
| validation-fixed | stress | 77.13% | 72.63% | 0.990 | 41.67% | 0/96 |
| validation-fixed | ood | 73.73% | 68.54% | 1.979 | 15.62% | 0/96 |
| feedback | mild | 86.51% | 84.11% | 1.438 | 34.38% | 1/96 |
| feedback | stress | 78.56% | 72.26% | 5.792 | 8.33% | 0/96 |
| feedback | ood | 73.73% | 66.60% | 10.406 | 8.33% | 0/96 |
| ridge | mild | 81.97% | 79.98% | 0.146 | 85.42% | 0/96 |
| ridge | stress | 78.13% | 72.97% | 1.698 | 36.46% | 0/96 |
| ridge | ood | 74.46% | 68.72% | 4.333 | 15.62% | 0/96 |
| legacy-ppo | mild | 81.65% | 78.48% | 0.139 | 86.11% | 0/288 |
| legacy-ppo | stress | 76.51% | 69.82% | 0.615 | 58.33% | 0/288 |
| legacy-ppo | ood | 73.24% | 65.74% | 1.312 | 28.12% | 0/288 |
| history-ppo | mild | 81.59% | 79.02% | 0.142 | 85.76% | 0/288 |
| history-ppo | stress | 76.82% | 71.22% | 0.802 | 50.00% | 0/288 |
| history-ppo | ood | 73.49% | 67.14% | 1.646 | 21.88% | 0/288 |
| risk-ppo | mild | 81.65% | 78.48% | 0.139 | 86.11% | 0/288 |
| risk-ppo | stress | 76.51% | 69.82% | 0.615 | 58.33% | 0/288 |
| risk-ppo | ood | 73.24% | 65.74% | 1.312 | 28.12% | 0/288 |
| risk-no-curriculum | mild | 81.65% | 78.48% | 0.139 | 86.11% | 0/288 |
| risk-no-curriculum | stress | 76.51% | 69.82% | 0.615 | 58.33% | 0/288 |
| risk-no-curriculum | ood | 73.24% | 65.74% | 1.312 | 28.12% | 0/288 |

### Findings

- Risk-PPO and no-curriculum risk-PPO are identical on every matched test trial for each seed: greedy policies choose only (dose index 2, etch index 2) or (3,2), i.e. 1.05 or 1.30 and +20 nm. Archived PPO chooses the same recipes with the seed correspondence permuted, giving identical aggregate results. The new history features do not demonstrate useful adaptive control with this training budget. The ridge controller actually uses three etch choices, including 68 neutral and one erosion action in 288 evaluation trials.
- Stress risk-PPO mean defects 0.6146 vs 6.9271 for Adam fixed (~91.1% reduction), topology-free rate 58.33% vs 1.04%, but mean IoU 76.51% vs 79.27%, lower-tail CVaR 69.82% vs 73.97%. Not a net improvement in all objectives. Constraints are not satisfied on stress/OOD, and acceptance constraint is unmet everywhere. Dual variables increased as intended; all risk policies had zero acceptance in their final 32-episode training batch.
- No curriculum advantage established. History-only PPO has somewhat higher stress/OOD tail fidelity but worse topology than risk-PPO. All nine new policies yield zero accepted trials. Fixed Adam and feedback each pass 1/96 mild trials. No policy passes stress or OOD.
- Ridge OOD CVaR 68.72% is best among the tested methods, but OOD mean IoU 74.46% vs Adam fixed 74.59%; paired stratified bootstrap for the difference is −0.13 pp (95% interval −0.68 to +0.43 pp). No superiority claim. Stress paired IoU difference of risk-PPO vs Adam fixed is −2.76 pp (−3.12 to −2.43 pp). Intervals resample trial pairs within four fixed layouts, averaging policy seeds first. They do not quantify design-level or physical uncertainty.
- Acceptance = IoU ≥0.90 AND zero component discrepancies. Counts across seeds reuse the same scenarios and are not independent binomial samples. Per-layout Wilson intervals are included in raw data. Defects are raster topology discrepancies, not electrical failures.

## Verification and limitations

296 inherited tests, 323 total passing, 3 skipped modules/tests corresponding to missing Gymnasium, gdstk and configured OpenILT assets. Dependency retries logged: no matching distributions for Gymnasium/gdstk, DNS failure for OpenILT/GDrive, LithoBench repository command timed out. No actual external data or reference simulator was run. Byte-identical original 6,000-episode benchmark; 188 of 193 inherited files unchanged, five changed only for version, documentation and CI; no removals. CI not run remotely. No physical chip fabrication, calibrated sensor, vector lithography or electrical testing. No new SAC since controls remain discrete. Training budget deliberately modest and two independent test design groups limit generalisation; future work needs stronger environments, larger design datasets, independently calibrated metrology and longer manufacturing horizons. No remote repo or portfolio modified.

## Reproduction

Run `python -m pytest -q -rs` and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m siliconzero.robust_demo`. See README for resumable training API. Outputs are overwritten on rerun; retain shipped results. See `results/mvp08/environment.json`, `regression.json`, `actions.json`, `summary.csv`, `robust.json`, `dependency-attempt.txt` and `tests.txt`. References in docs/sources.md.
