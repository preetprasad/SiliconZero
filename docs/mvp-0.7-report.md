# MVP 0.7 — Deep reinforcement learning for stochastic lithography

## Scope and reproducibility

Native PyTorch DQN (replay capacity 4096, batch 64, Huber TD loss, target sync every 50 updates, epsilon 0.95→0.05), categorical PPO (32 episodes per rollout, 4 epochs, clipping 0.2, value weight 0.5, entropy weight 0.01, normalized two-step Monte Carlo advantages), and tabular Q-learning (step size 0.15). Discount is 1 because the episode has two decisions and zero intermediate reward. DQN and PPO use two 48-unit tanh hidden layers and Adam lr 0.001; action masking excludes invalid etch actions. Public one-hot input is 25 entries: stage (3), previous exposure (6 including sentinel), noisy area bin (8 including sentinel), target area bin (4), mask-to-target area bin (4). No hidden noise, seed, sample ID or ground-truth print is passed to the policy. Reward = IoU − 0.03 min(component discrepancies, 5) + 0.1 × acceptance; acceptance is IoU >= 0.90 and no component discrepancies. Reward feedback is privileged terminal supervision, not a deployable sensor. The topology penalty caps at 5, limiting sensitivity to very severe defects.

## Experiment protocol

Six training designs (12 tiles), two validation designs (4 tiles), two test designs (4 tiles), inherited manifest verified and split preserved. Adam masks on train/validation generated with the same 40-unit settings as MVP 0.5; test masks reused from MVP 0.5. This is policy generalisation conditional on per-layout inverse optimisation, not end-to-end unseen-design mask prediction. Training seeds 71,72,73; each method 800 episodes/1600 decisions per seed (7200 episodes total). Separate partition namespaces, matched training scenario schedules by seed, and paired evaluation seeds across policies and regimes. Curriculum: 200 quiet, 200 mild, remaining 400 random mild/stress. No no-curriculum ablation. Validation selects one fixed recipe among 15 candidates using 8 trials per tile/regime and terminal reward; selected exposure index 2 (dose 1.05), etch index 2 (+1 px). All learned final checkpoints evaluated, not selected by test performance. Test uses 48 trials per tile/regime, 192 per regime per policy, 4992 policy-trial evaluations across 13 policies/replicates. Each baseline uses the same corrected mask except initial-fixed, which uses initial mask. All models run on CPU, PyTorch 2.10.0+cpu.

## Results

Mean values average tiles and, for learned methods, all three seeds. CVaR is mean of per-tile worst 10% IoU. Acceptance counts across seeds are repeated evaluations on the same scenarios, not independent samples. Per-tile Wilson intervals and per-trial actions are in learning.json.

| Method | Regime | IoU (%) | CVaR (%) | Reward | Defects | Accepted |
|---|---|---:|---:|---:|---:|---:|
| initial-fixed | mild | 73.62 | 71.77 | 0.7211 | 0.51 | 0/192 |
| initial-fixed | stress | 71.19 | 67.14 | 0.6233 | 3.12 | 0/192 |
| adam-fixed | mild | 86.36 | 83.38 | 0.8214 | 1.46 | 3/192 |
| adam-fixed | stress | 79.00 | 71.92 | 0.6550 | 7.28 | 0/192 |
| validation-fixed | mild | 81.66 | 76.73 | 0.8124 | 0.14 | 0/192 |
| validation-fixed | stress | 75.98 | 65.10 | 0.7471 | 0.42 | 0/192 |
| feedback | mild | 86.32 | 82.96 | 0.8212 | 1.45 | 3/192 |
| feedback | stress | 78.62 | 71.65 | 0.6716 | 5.89 | 0/192 |
| tabular | mild | 81.94 | 76.58 | 0.8023 | 0.57 | 0/576 |
| tabular | stress | 74.88 | 60.77 | 0.7022 | 2.33 | 0/576 |
| dqn | mild | 83.65 | 80.87 | 0.8205 | 0.55 | 3/576 |
| dqn | stress | 77.95 | 71.76 | 0.7110 | 3.19 | 0/576 |
| ppo | mild | 81.57 | 77.51 | 0.8118 | 0.13 | 0/576 |
| ppo | stress | 76.24 | 67.34 | 0.7428 | 0.66 | 0/576 |

DQN has the highest learned-method mean IoU; fixed Adam has higher mean IoU and mild acceptance rate. PPO reduces stress component discrepancies from 7.28 to 0.66 on average but has lower mean IoU, zero acceptance, and lower tail fidelity. Validation-fixed outperforms average PPO in stress reward (0.7471 vs 0.7428), and two PPO seeds exactly reproduce that fixed recipe on the held-out observations. No robust manufacturing success, no algorithmic superiority claim.

## Verification and limitations

296 tests passed; 3 skips (gdstk, Gymnasium, OpenILT). Prior 270 tests and 6000-episode legacy benchmark reproduced; legacy JSON byte identical. Six neural inference checkpoints and three tabular tables supplied. Checkpoints do not save optimizer/RNG/replay for resume. Native environment not a Gymnasium subclass; optional legacy adapter preserved. Gymnasium/gdstk install attempts failed; repository and dataset host access failed. No real LithoBench/OpenILT or physical measurements. Continuous-action SAC deferred because existing dose and etch contracts are discrete; a scientifically justified continuous exposure/etch model and hybrid policy are future work. No mock external dependencies. Same episode counts are not equal wall time or gradient update counts. Two test designs preclude general conclusions; 48 trials per tile may miss rare failures. Observation summaries lack spatial defect morphology; no recurrent belief state. No electrical functionality or calibrated semiconductor physics. CI job added but not remotely run.

## Next milestone

MVP 0.8: robust reward and constrained policy optimisation, richer physically plausible metrology, recurrent/history-aware policy, curriculum ablation, comparison with validation-tuned fixed and exact small action-space baselines, independent stochastic acceptance and tail-risk evaluation.
