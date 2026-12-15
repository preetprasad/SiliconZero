# SiliconZero 1.1 — stochastic inverse lithography and feasibility recovery

## Scope
Cumulative implementation from the archived 1.0.0 release. Baseline: 372 passing tests,
three optional integration skips. The purpose is to test whether changing the mask rather
than adding RL complexity can recover feasible outcomes. No external calibration or new
RL training. All experimental designs are synthetic.

## Method
For each target, start with its archived Adam mask and a 2x2 tile mask parameterisation
(40 nm wafer-plane tile pitch). Sample six fixed disturbance realisations per layout,
three mild and three stress, with independent global focus, dose, overlay, correlated
spatial exposure and threshold fields. Given effective exposure E and positive threshold T,
print if N/P >= T, where N ~ Poisson(P E). The conditional print probability is
Pr(N >= k) with k the minimum integer satisfying k/P >= T. Its derivative with respect
to E is P Pr(N=k-1). The expected binary pixel mismatch for target t is t+(1-2t)p.
This is exact conditional pixelwise expectation within the proxy, not expected IoU,
topology, acceptance, or full joint CVaR. With photon noise disabled, use a smooth
sigmoid instead of a hard threshold. Aggregate six losses using normalized log-sum-exp
(risk=10), with smooth TV and binarisation penalties (0.01 and 0.02 respectively).
The sparse bilinear overlay matrix matches inherited image interpolation; its transpose
and the complex optical adjoint propagate the gradient to mask tiles, including padded
optics. Full finite-difference checks pass for quiet, mild and stress configurations.

Adam (16 steps) retains the best soft iterate, then chooses between the binary projection
and starting mask based on the same objective subject to raster constraints. Gradient-ranked
binary tile flips accept only decreasing objective, with at most 18 objective calls in the
polish stage and perimeter cap twice the starting mask perimeter. The joint variant performs
two bounded coordinate search passes over dose, focus, x and y, shrinking step sizes by half,
then eight extra Adam steps and binary refinement. This is local derivative-free continuous
setpoint optimisation, not exhaustive continuous optimisation. The fit uses neutral etch;
all refits select one discrete etch index using mean IoU over six separate fitting-time
noise seeds (all selected neutral). No physical etch-depth model is asserted.

## Protocol
Four archived test layouts (one each from four original design groups, first four in manifest).
This is a per-design mask fitting problem, not unseen-design policy generalisation. Training
field seeds start at 1100000 + layout_index*1000; separate etch selection uses offset 100.
Evaluation uses seed 1190000 + layout_index*10000 + regime_index*1000 + trial_index.
12 trials per layout per mild/stress/OOD regime. Compare archived Adam, quiet refit,
stochastic mask and joint mask/control on identical seed schedules. Quiet and stochastic
fit use same step/polish caps and six ensemble entries; quiet entries are identical fields.
Joint variant has extra work, so no claim of equal-compute superiority. Actual Poisson draws
are rate-dependent even under matched seeds. No policy is trained.

For feasibility, evaluate first four disturbance trials per layout/regime for every method.
Each receives identical finite candidate sets: 12 dose-only setpoints, 16 Sobol joint controls,
plus the fitted joint setpoint if new, and three discrete etch biases. In this run 87 recipes
per mask/scenario. Hindsight reports maximum IoU and separately whether any candidate
passed; defects and CVaR describe the maximum-IoU candidate, not necessarily the passing one.
No deployed policy may inspect future outcomes.

## Results

| Method | Regime | Mean IoU | Pooled CVaR10 | Mean defects | Accepted |
|---|---|---:|---:|---:|---:|
| archived-adam | mild | 0.7364 | 0.4570 | 3.167 | 0/48 |
| archived-adam | stress | 0.6794 | 0.4390 | 11.042 | 0/48 |
| archived-adam | ood | 0.6402 | 0.4274 | 19.062 | 0/48 |
| joint-mask-control | mild | 0.7895 | 0.5634 | 1.250 | 2/48 |
| joint-mask-control | stress | 0.7156 | 0.4699 | 9.875 | 0/48 |
| joint-mask-control | ood | 0.6584 | 0.4326 | 20.354 | 0/48 |
| quiet-refit | mild | 0.7879 | 0.5336 | 0.792 | 7/48 |
| quiet-refit | stress | 0.7097 | 0.4574 | 5.708 | 0/48 |
| quiet-refit | ood | 0.6654 | 0.4083 | 13.167 | 0/48 |
| stochastic-mask | mild | 0.7899 | 0.5744 | 1.021 | 0/48 |
| stochastic-mask | stress | 0.7148 | 0.4907 | 9.312 | 0/48 |
| stochastic-mask | ood | 0.6674 | 0.4474 | 19.521 | 0/48 |

| Hindsight mask | Regime | Mean best IoU | Maximum IoU | Scenarios with any accepted recipe |
|---|---|---:|---:|---:|
| archived-adam-hindsight | mild | 0.7415 | 0.8747 | 0/16 |
| archived-adam-hindsight | stress | 0.7037 | 0.8451 | 0/16 |
| archived-adam-hindsight | ood | 0.6737 | 0.8170 | 0/16 |
| joint-mask-control-hindsight | mild | 0.8081 | 0.9017 | 2/16 |
| joint-mask-control-hindsight | stress | 0.7454 | 0.8649 | 0/16 |
| joint-mask-control-hindsight | ood | 0.7048 | 0.8351 | 0/16 |
| quiet-refit-hindsight | mild | 0.7952 | 0.9159 | 3/16 |
| quiet-refit-hindsight | stress | 0.7387 | 0.8710 | 0/16 |
| quiet-refit-hindsight | ood | 0.7146 | 0.8562 | 0/16 |
| stochastic-mask-hindsight | mild | 0.8010 | 0.9021 | 2/16 |
| stochastic-mask-hindsight | stress | 0.7394 | 0.8665 | 0/16 |
| stochastic-mask-hindsight | ood | 0.7076 | 0.8390 | 0/16 |

Work accounting: {'fit_objectives': 542, 'fit_gradients': 348, 'fit_ensemble_forward_equivalents': 5340, 'etch_selection_recipes': 216, 'evaluation_recipes': 576, 'diagnostic_recipes': 16704}. Forward-equivalent proxy counts each ensemble member per forward and per adjoint; kernel construction and etch selection separately excluded.

Accepted candidate counts (not independent trials): {'stochastic-mask-hindsight': 2, 'joint-mask-control-hindsight': 2, 'quiet-refit-hindsight': 8}. All occurred in mild conditions.
All 7 quiet-refit deployment passes occurred on sz09_d005_t0. Two joint-control passes occurred on two designs. All methods fail strict acceptance in stress and OOD. The stochastic mask raises mean and pooled lower-tail IoU relative to archived Adam in all regimes but passes zero deployment trials. Quiet refit is the strongest acceptance baseline and has fewer stress/OOD defects. Joint optimisation does not dominate fixed-control stochastic fitting. All 12 fitted masks meet their tile/perimeter caps; 108 binary flips accepted in total.

## Optical and geometry convergence

| Pitch (nm) | Binary area error (nm²) | Relative intensity L2 vs 5 nm |
|---:|---:|---:|
| 20 | 1732 | 0.00369957 |
| 10 | 1168 | 0.00064308 |
| 5 | 357 | 0.00000000 |
Same physical 1280 nm square window, one off-grid polygon of exact area 162532 nm², exact pixel fractional coverage used as amplitude, 80 nm defocus, quadrupole optics. Fine intensity block-averaged to the coarser grid. Coverage-area conservation holds at each pitch. The 5 nm result is a numerical reference only; this is not a stochastic convergence experiment. Photon scale, morphology and stochastic fields do not have verified resolution-independent physical calibration. No high-resolution stochastic yield claim.

## Verification and limitations
393 passed, 3 skipped; 21 new tests. The initial test typo for the inherited padded boundary
name was corrected before the final test run. Independent summary and candidate-list audit
verified 16,704 candidates and 576 deployment rows; this audit does not rerun the entire
physics experiment. A small complete mask-fit replay test is exact. Original 6,000-episode
Q-learning benchmark reproduced byte-for-byte. Chromium tested the cumulative frontend
including nine canvases, new mask/layout/regime/diagnostic selectors and mobile overflow;
no JavaScript errors or network requests. Browser shows archived data only.

The small four-group, reused synthetic dataset and six-member fitting ensemble limit inference.
No confidence interval is claimed across designs; pooled CVaR combines design difficulty and
within-design noise. The 90% IoU + zero component discrepancy criterion is a research proxy,
not physical yield. Mask perimeter/tile caps are not foundry DRC. The fit objective is not
acceptance-aware or topology-aware; greater soft objective improvement may hurt real
acceptance. No continuous physical etch model, EUV calibration or electrical verification.
No new RL training until feasibility is more reliable; quiet refit and stochastic masks should
remain competing baselines. Pending Gymnasium and gdstk installation attempts failed;
OpenILT/LithoBench repository and dataset-host connectivity failed (see log). No external
validation fabricated. No remote repository or website modified.

## Literature context
Robust mask synthesis under focus variation and multi-resolution mask optimisation are
established research directions; the implementation here is a separate uncalibrated proxy.
- Robust pixel-based source and mask optimization for inverse lithography: https://www.sciencedirect.com/science/article/pii/S0030399212003015
- A hierarchical inverse lithography method considering optimization and manufacturability limit by gradient descent: https://www.mdpi.com/2072-666x/16/7/798
- Review of inverse lithography AI approaches: https://www.nature.com/articles/s41377-025-01923-w
