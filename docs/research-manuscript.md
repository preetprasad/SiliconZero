# SiliconZero: Feasibility-first reinforcement learning for computational lithography

**Research manuscript draft — version 1.0.0, 14 December 2026**  
Not peer reviewed. Author attribution and publication license to be confirmed by project owner.

## Abstract

Reinforcement learning (RL) is attractive for sequential manufacturing control, but higher policy complexity does not imply physical feasibility. SiliconZero is a reproducible, uncalibrated scalar computational lithography environment combining hierarchical mask layouts, partially coherent optical imaging, inverse mask optimisation, stochastic manufacturing proxies and discrete RL controllers. We evaluate the limits of a two-stage exposure/etch environment using fresh procedural design groups, controlled training budgets and exhaustive retrospective recipe enumeration. In the MVP 0.9 benchmark, fifteen neural policies trained on three seeds converged to fixed recipes; no candidate among 8,640 exhaustive discrete evaluations met a 90% intersection-over-union (IoU) threshold and component-correctness requirement. In a subsequent exploratory study with continuous relative exposure, focus and alignment setpoints, 12,096 sampled recipe evaluations over 144 new disturbance scenarios on the same sixteen held-out layouts improved OOD mean hindsight IoU from 66.81% to 69.25%, but no sampled recipe achieved acceptance. Conventional fixed-mask control remained competitive. These negative results motivate evaluating feasible action spaces and measurement sufficiency before scaling RL. All data are synthetic; no claims of experimental semiconductor yield or independent simulator agreement are made.

**Keywords:** computational lithography, inverse lithography, partially observable control, reinforcement learning, process variability, feasibility audit.

## 1. Introduction

Lithography converts mask geometry into a patterned resist using an optical projection system. Exposure dose, focus and alignment affect pattern transfer, and process-window calibration evaluates the range of usable conditions [1,2]. Inverse lithography corrects mask geometry computationally; OpenILT and LithoBench provide relevant independent research implementations and benchmarks [3,4]. Our goal is to create a transparent environment for investigating where sequential RL adds value. This paper is not a claim of state-of-the-art benchmark performance, an actual EUV simulation, or an industrial process recipe.

Our contributions are (i) a modular simulation stack with a tested discrete optical formulation and inverse gradient, (ii) stochastic manufacturing control and risk-sensitive evaluation, (iii) reproducible synthetic design-level experiments, and (iv) a feasibility-first diagnostic contrasting deployable control with retrospective selection. A software release preserves all earlier experiments and records new continuous-control results.

## 2. Model and methods

The reference model uses a 193 nm wavelength, numerical aperture 0.75, 20 nm wafer-plane raster pitch and 64 × 64 pixels. A scalar partially coherent thin-mask model computes I(x)=sum_s w_s |F^{-1}(M H_s)|², where M is the mask spectrum and H_s a shifted aberrated pupil. Abbe integration, explicit Hopkins transmission cross coefficients and coherent-system decomposition (SOCS) were verified against each other on small numerical grids in MVP 0.3. The maximum reported Abbe–SOCS intensity difference was 4.44e-16. The model does not solve vector electromagnetic mask effects, resist chemistry, plasma etch or physical material-stack deposition.

The resist is a threshold on effective exposure; inverse optimisation uses a smooth sigmoid relaxation and analytical adjoints. Binary verification uses the hard threshold and a one-pixel erosion, neutral transfer or dilation. In MVP 0.4, directional finite differences verified adjoint gradients. Geometric verification uses IoU, mismatch area, approximate raster nearest-edge distances and four-connected component correspondence; it is not electrical LVS/DRC. A process outcome passes only if IoU >= 0.90 and no missing, merged, split or extraneous connected components are detected.

Global focus is Gaussian; global dose and spatial dose/threshold multipliers are mean-preserving lognormal. A wrapped Gaussian field provides spatial correlation, and Poisson counts approximate effective exposure shot noise. Bilinear image shifts approximate alignment error. The agent sees public target/mask summaries and a noisy downsampled resist measurement, not the true disturbance. Noise scales and sensor parameters are illustrative and uncalibrated.

The original two-decision environment has five doses and three etch actions. DQN, categorical PPO, and projected primal-dual PPO were implemented in earlier releases. Risk-PPO combines mean IoU with lower-tail CVaR and penalises topology failure and rejection via adaptive multipliers. Exact episode-boundary checkpoint resumption was demonstrated in MVP 0.8. The present study does not introduce a continuous-action RL policy.

## 3. Experimental design

### 3.1 Discrete benchmark (MVP 0.9)

24 procedural design groups, two tiles each, were partitioned 12/4/8 groups into train/validation/test. The 48 masks were generated with an equal 40-unit forward-equivalent inverse-optimisation budget. Neural variants used 120 or 480 training episodes, three seeds, matched schedules and channel ablations with unchanged network architecture. The supervised baseline used 480 fabrication calls per seed but could enumerate action counterfactuals. All held-out controllers shared 16 test tiles × 12 seeds × 3 regimes = 576 scenarios; the hindsight audit enumerated all 15 recipes. Statistical comparisons used paired original-design-group bootstrap intervals. They quantify variation under the procedural generator, not physical wafer uncertainty.

### 3.2 Continuous-control exploration (MVP 1.0)

We reused the 16 test layouts and fixed masks (not pristine new designs), with fresh seeds [100906, tile index, trial index], three per tile per regime, giving 144 scenarios. Commanded dose d is bounded to [0.65,1.6], commanded focus correction to ±120 nm and x/y alignment correction to ±20 nm. Actual focus and alignment equal the sampled disturbance plus the commanded correction. Etching remains discrete; extrapolating the raster morphology to continuous etch depth would be scientifically unjustified. The candidate sets are nested: five legacy exposures, 12 dose-only exposures, then 28 including 16 scrambled Sobol points (seed 1001). Each exposure is evaluated for three etch actions. The retrospective best-IoU candidate and the best acceptance-prioritised candidate are recorded independently. These are finite search diagnostics, not globally optimal or deployable controllers. The nominal planner selects using quiet-model utility and then executes independently of realised noise. The fixed Adam baseline uses its original exposure and neutral etch. No new RL training was undertaken.

The main comparison reports arithmetic mean IoU, mean component discrepancies, maximum IoU, any acceptance and pooled empirical lower 10% CVaR. Pooled CVaR differs from MVP 0.9's average within-tile CVaR, and should not be compared directly. Three trials per tile are insufficient for broad inference about physical variability.

## 4. Results

MVP 0.9 found that increasing the training budget from 120 to 480 episodes improved stress mean IoU from 63.19% to 64.73% (paired group-bootstrap difference about 1.53 pp, 95% interval +0.70 to +2.23). Removing spatial metrology produced identical greedy choices to the full-observation policies. All 15 new neural policies selected a fixed recipe across the held-out scenarios. Fixed Adam achieved 69.42% stress IoU and 10.51 mean component discrepancies; high-budget Risk-PPO achieved 64.73% and 2.06 respectively. No sampled discrete recipe reached the acceptance threshold. These observations are evidence against assuming more training alone solves the current task.

| Method, MVP 1.0 | Mild mean IoU | Stress mean IoU | OOD mean IoU | OOD pooled CVaR10 | OOD mean discrepancies |
|---|---:|---:|---:|---:|---:|
| Legacy hindsight | 75.91% | 70.01% | 66.81% | 45.97% | 7.96 |
| Dose hindsight | 76.26% | 70.60% | 67.38% | 47.15% | 7.06 |
| Joint hindsight | 76.40% | 71.91% | 69.25% | 47.33% | 6.56 |
| Fixed Adam | 75.90% | 69.34% | 64.85% | 42.61% | 18.25 |
| Nominal planner | 74.32% | 67.99% | 63.50% | 42.61% | 15.67 |

No sampled candidate met acceptance (0/12,096 candidate recipe evaluations; 0/144 scenarios). Expanded search maximum IoU: mild 89.49%, stress 85.33%, OOD 83.53%. Mean best OOD IoU rises 2.44 pp relative to the nested original recipe set; monotonicity is guaranteed by inclusion, so this is an estimate of opportunity from the finite set, not evidence of algorithmic superiority. Nominal planner reduces OOD discrepancies relative to fixed Adam but reduces mean IoU. The expanded controls do not establish feasibility within the studied sampled set.

## 5. Discussion

The short horizon, fixed masks, limited etch actions and coarse metrology restrict the opportunity for adaptive policy learning. A fixed policy is not necessarily a failure if the action space is small and observations are insufficient. Optimising a sigmoid surrogate can also lose quality after binary projection. Higher-fidelity modelling, better stochastic mask optimisation, larger design populations and calibrated sensors may be more valuable than larger neural networks. Continuous control may create a useful SAC or hybrid-policy setting, but this requires evidence of reachable desirable outcomes and meaningful observations. Hindsight selection uses privileged outcomes and can overestimate achievable performance; the nested finite search does not prove impossibility anywhere outside the sampled candidates.

## 6. Reproducibility and limitations

The source archive includes the legacy benchmarks, seed schedules, manifest and checkpoint files, raw 1.0 candidate records, gallery arrays, SHA-256 experiment registry and offline visualisation. Run `python -m pytest -q -rs`, `python -m siliconzero.cli verify`, `python -m siliconzero.cli audit`, and `python -m siliconzero.cli replay-legacy`. The new continuous run can be regenerated using `python -m siliconzero.cli benchmark` in a separate copy. The local suite passes 372 tests with three skipped entries. The original benchmark replay is byte-identical; all expanded candidate selections and summary metrics are independently recomputed. External Gymnasium/gdstk installation and LithoBench/OpenILT asset acquisition were blocked, so independent interoperability and real data validation remain pending. The present study is synthetic, single-layer and uncalibrated; it does not measure manufacturing yield, device performance or real silicon defects. There is no public deployment or peer review.

## 7. Conclusion

Feasibility audits are an essential complement to RL benchmarking. In this research environment, neither increased training nor a finite expansion of continuous scanner controls yielded accepted manufactured patterns on the tested scenarios. This is a useful, falsifiable result that motivates improving the process model, masks and control horizon before claiming autonomous chip manufacture.

## References and software resources

1. UCSB Nanofab, *Lithography Calibration — Analyzing a Focus-Exposure Matrix*. https://wiki.nanofab.ucsb.edu/wiki/Lithography_Calibration_-_Analyzing_a_Focus-Exposure_Matrix
2. SEMI, *Changes and Challenges Abound in Multi-patterning Lithography*. https://www.semi.org/en/changes-and-challenges-abound-multi-patterning-lithography
3. LithoBench, NeurIPS 2023 benchmark repository and data instructions. https://github.com/shelljane/lithobench
4. OpenILT research implementation. https://github.com/OpenOPC/OpenILT
5. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. https://arxiv.org/abs/1707.06347
6. Achiam et al., *Constrained Policy Optimization*, 2017. https://proceedings.mlr.press/v70/achiam17a.html
7. Mnih et al., *Human-level control through deep reinforcement learning*, Nature 518, 529–533 (2015). https://doi.org/10.1038/nature14236

The accumulated research source register is in `docs/sources.md`. References provide methodological context; none constitute external validation of the new results.
