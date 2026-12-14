# SiliconZero MVP 0.9 — scientific benchmarking report

## Scope and protocol

This release is cumulative on MVP 0.8.0. The experiments use synthetic procedural geometry only, not LithoBench, OpenILT or a calibrated fabrication process. The generator uses seed 90641, creates 24 design groups with two sibling 64×64 tiles per group, and assigns 12/4/8 groups to train/validation/test. Exact decoded target hashes are unique and do not intersect the MVP07 target archive. The four procedural motif families are elbows, parallel lines, U shapes and contact-like motifs. Geometry diversity is still limited, and exact duplicates are not a near-duplicate audit. Every tile receives 40 forward-equivalent mask optimisation units using the inherited Adam inverse solver (2×2 grid, nine process corners). All policies except initial-fixed use the same optimised masks. The initial-fixed uses the uncorrected target mask. Per-target optimisation on a test layout is design preparation, not training the controller on test outcomes.

Training uses three seeds (91,92,93), a common randomised domain schedule, separate seed namespaces, and no curriculum to preserve matched schedule prefixes. Risk-Low uses 120 episodes, Risk-High and each observation/reward ablation use 480. Every network has the same 217 input dimensions; ablations zero channels. No-Metrology keeps the inherited scalar metrology and public spatial target/mask. Coarse removes all 192 spatial features. Legacy-Reward switches off the combined risk and constraint objective, not an isolated CVaR-only change. Final greedy policies are used without seed selection. Budget comparison measures full fabrication rollouts, not CPU time, FLOPs, gradient updates or equal counterfactual information.

## Work accounting

| Operation | Count |
|---|---:|
| Mask forward-equivalent units | 1,920 |
| New neural policy training episodes | 6,120 |
| Neural gradient updates | 768 |
| Supervised model training rollouts | 1,440 |
| Validation recipe/model selection rollouts | 1,920 |
| Nominal exhaustive planning rollouts | 240 |
| Held-out deployable controller rollouts | 14,976 |
| Privileged recipe enumeration rollouts | 8,640 |
| Additional deterministic high-budget training replay | 480 |

The model-based supervised controller receives exactly 480 training fabrication calls per seed, enumerating all 15 recipes on 32 sampled training scenarios; exposure is selected on validation data. The validation-fixed controller screens all 15 global recipes on validation data. The nominal-exhaustive controller evaluates all 15 recipes per test target with a quiet model, then commits to one recipe before stochastic test evaluation. It has extra test-time computation but no access to actual test disturbances. The oracle is NOT a deployable baseline: it sees all true outcomes for each matched seed and ranks acceptance first, topology second, IoU third. Photon draws are seed-matched but rate-dependent. The oracle also records maximum IoU separately.

## Held-out results

Each regime has 16 tiles × 12 trials = 192 unique seeded scenarios. Neural and supervised aggregates combine three policies evaluated on the same scenarios. All accepted counts are zero. CVaR is the mean of per-tile/per-policy lower 10% CVaR. With only 12 trials per tile, this statistic is noisy.

### mild

| Method | Mean IoU | CVaR | Mean defects | Topology correct | Accepted |
|---|---:|---:|---:|---:|---:|
| initial-fixed | 68.33% | 64.24% | 1.69 | 56.25% | 0/192 |
| adam-fixed | 75.85% | 73.64% | 2.95 | 20.31% | 0/192 |
| validation-fixed | 66.15% | 62.23% | 1.64 | 43.75% | 0/192 |
| feedback | 75.43% | 72.28% | 2.78 | 20.83% | 0/192 |
| archived-risk | 67.50% | 64.06% | 1.55 | 42.71% | 0/576 |
| risk-low | 65.85% | 62.38% | 1.77 | 36.98% | 0/576 |
| risk-high | 67.50% | 64.06% | 1.55 | 42.71% | 0/576 |
| no-metrology | 67.50% | 64.06% | 1.55 | 42.71% | 0/576 |
| coarse | 65.54% | 62.52% | 1.91 | 30.21% | 0/576 |
| legacy-reward | 68.53% | 66.02% | 1.61 | 34.90% | 0/576 |
| model | 66.15% | 62.23% | 1.64 | 43.75% | 0/576 |
| nominal-exhaustive | 74.21% | 71.22% | 2.50 | 31.77% | 0/192 |

### stress

| Method | Mean IoU | CVaR | Mean defects | Topology correct | Accepted |
|---|---:|---:|---:|---:|---:|
| initial-fixed | 62.88% | 54.17% | 7.06 | 0.52% | 0/192 |
| adam-fixed | 69.42% | 63.20% | 10.51 | 0.00% | 0/192 |
| validation-fixed | 63.55% | 54.85% | 1.99 | 31.77% | 0/192 |
| feedback | 68.69% | 62.86% | 7.82 | 4.17% | 0/192 |
| archived-risk | 64.73% | 57.39% | 2.06 | 29.17% | 0/576 |
| risk-low | 63.19% | 55.84% | 2.48 | 24.31% | 0/576 |
| risk-high | 64.73% | 57.39% | 2.06 | 29.17% | 0/576 |
| no-metrology | 64.73% | 57.39% | 2.06 | 29.17% | 0/576 |
| coarse | 62.84% | 56.83% | 2.96 | 16.84% | 0/576 |
| legacy-reward | 65.55% | 60.94% | 2.61 | 19.10% | 0/576 |
| model | 63.55% | 54.85% | 1.99 | 31.77% | 0/576 |
| nominal-exhaustive | 67.76% | 60.84% | 9.15 | 5.21% | 0/192 |

### ood

| Method | Mean IoU | CVaR | Mean defects | Topology correct | Accepted |
|---|---:|---:|---:|---:|---:|
| initial-fixed | 59.24% | 48.23% | 12.30 | 0.00% | 0/192 |
| adam-fixed | 64.95% | 56.54% | 18.52 | 0.00% | 0/192 |
| validation-fixed | 61.70% | 50.46% | 2.54 | 21.35% | 0/192 |
| feedback | 64.28% | 56.99% | 12.60 | 1.56% | 0/192 |
| archived-risk | 62.45% | 52.74% | 2.68 | 19.44% | 0/576 |
| risk-low | 61.08% | 51.76% | 3.24 | 15.10% | 0/576 |
| risk-high | 62.45% | 52.74% | 2.68 | 19.44% | 0/576 |
| no-metrology | 62.45% | 52.74% | 2.68 | 19.44% | 0/576 |
| coarse | 60.46% | 53.06% | 3.95 | 8.85% | 0/576 |
| legacy-reward | 62.59% | 56.31% | 3.52 | 11.28% | 0/576 |
| model | 61.70% | 50.46% | 2.54 | 21.35% | 0/576 |
| nominal-exhaustive | 63.45% | 54.11% | 15.96 | 3.12% | 0/192 |

## Exhaustive feasibility audit

| Regime | Recipe calls | Best observed IoU | Mean scenario-max IoU | Scenarios with topology-correct recipe | Scenarios with accepted recipe |
|---|---:|---:|---:|---:|---:|
| mild | 2880 | 88.69% | 75.93% | 110/192 | 0/192 |
| stress | 2880 | 84.85% | 70.07% | 87/192 | 0/192 |
| ood | 2880 | 83.03% | 66.58% | 60/192 | 0/192 |

No tested recipe reaches even 90% IoU. Therefore the existing action space and fixed masks cannot attain the acceptance threshold on these particular sampled conditions, even with perfect hindsight. This is not a proof of infeasibility for other masks, disturbances, geometries or process models. The quiet nominal planner is distinct from the hindsight oracle.

## Paired ablations

Risk-High minus comparator, mean IoU percentage points and 95% group bootstrap percentile intervals (2,000 resamples, eight design groups). Policy seed repeats are averaged first; groups and paired trial observations within groups are resampled. Intervals are exploratory, not adjusted for multiple comparisons, conditional on sampled policies and synthetic generator. They do not represent real-world variability or training-seed uncertainty.

| Comparator | Mild difference [CI] | Stress difference [CI] | OOD difference [CI] |
|---|---|---|---|
| risk-low | +1.65 [+0.38, +2.67] | +1.53 [+0.70, +2.23] | +1.37 [+0.75, +1.92] |
| no-metrology | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| coarse | +1.95 [-1.08, +4.94] | +1.89 [-0.35, +4.04] | +1.99 [+0.24, +3.67] |
| legacy-reward | -1.04 [-4.43, +2.22] | -0.82 [-3.05, +1.45] | -0.14 [-1.97, +1.72] |
| model | +1.34 [-0.02, +2.92] | +1.18 [+0.33, +2.07] | +0.75 [+0.07, +1.46] |

## Policy-collapse audit

All 15 newly trained neural policies chose one fixed recipe over all 576 held-out scenarios per policy. All three archived Risk-PPO and all three supervised controllers also chose one recipe each. The three high-budget and three no-metrology policies had exactly matched decisions for corresponding seeds, and the archive yielded the same aggregate performance as high-budget Risk-PPO. Feedback and per-layout nominal planning used multiple recipes; the latter is not within-layout stochastic adaptation. The measured action entropy is zero for fixed policies. No neural adaptation advantage is demonstrated.

## Reproducibility and regression

The original 6,000-episode Q-learning JSON is byte-identical. The 323 inherited passing tests and 23 added test cases give 346 passing tests, 3 skipped entries. Regenerating the dataset produced exact targets and metadata, all mask hashes matched, and aggregate metrics and policy-collapse results were recomputed exactly from raw records. One full 480-episode Risk-High training run (seed 91) reproduced network tensors, trace and dual multipliers exactly; the entire experiment suite was not independently rerun. The new checkpoints contain model and optimiser state but the science-demo training schedule is not resumable; the original MVP08 exact-resume API remains intact.

## External integration retries

Gymnasium and gdstk installation failed (no matching distributions); GitHub DNS resolution failed for OpenILT and LithoBench; the Google Drive host connectivity check also failed. No official archive was downloaded or parsed. No canonical OpenILT outputs or physical data were fabricated. See dependency-attempt.txt. The CI workflow was extended but was not run remotely.

## Decision for MVP 1.0

Do not increase policy complexity as the primary response to these results. First expand physically justified process controls and mask/recipe co-optimisation, validate geometry and physics independently, and distinguish research software release from a validated manufacturing platform. The new data show that the fixed-mask two-stage environment is insufficient for the strict acceptance target on the fresh synthetic holdouts. External validation, calibrated resist and etching, multilayer and electrical simulation, and larger independent real-design datasets remain open.
