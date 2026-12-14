# MVP 0.4.0 — Numerical inverse lithography

## Scope and mathematical model

MVP 0.3 optical kernels are reused unchanged. For real mask amplitudes m = E p, where E repeats each bounded parameter across a square tile, let L_s = F^-1 diag(H_s) F, where H_s contains the square root of the normalized illumination weight. P pads with zeros (or is identity) and C crops to the physical field. The aerial intensity is I = C sum_s |L_s P m|². Full Abbe kernels or compiled SOCS kernels can be selected. The sigmoid resist proxy r = sigmoid(k(d I - threshold)) is a differentiable approximation to the inherited binary resist threshold, not chemical kinetics. Per-corner loss is mean squared difference from the binary target. All experiments use fixed dose, no differential etching.

For an intensity sensitivity q, the real mask gradient is 2 Re[P* sum_s L_s* ((C* q) (L_s P m))]. L_s* uses the complex conjugate transfer function, C* zero-pads and P* crops. E* sums the gradient across each tile. For the smooth resist, q = 2(r-target) r(1-r) k d/N. Each corner is weighted uniformly for mean risk or via softmax of beta times per-corner loss for the normalized log-sum-exp robust loss. The latter lies between mean and maximum corner loss. Nonperiodic smooth anisotropic TV and the mean m(1-m) penalty have separate analytic gradients. The loss is stable for the benchmark risk coefficient. No autograd is used.

## Algorithms and constraints

- Projected GD uses a parameter-count-scaled direction and backtracking, and retains the best soft iterate. Projected Adam uses bias-corrected moments and retains its best soft iterate. Both clip amplitudes to [0,1].
- Bayesian baseline uses a GP with fixed RBF kernel, standardized observed losses, Cholesky solves, seeded candidate pools and expected improvement. The searched family has two parameters: signed-distance bias and sigmoid softness. It is deliberately low dimensional and does not have the same capacity or cost as full mask optimization.
- Hard tile grid: each 2×2 pixel block shares one amplitude; final masks are binary with threshold 0.5. With 20 nm wafer pixels this is a 40 nm wafer-equivalent tile, not a physical reticle rule. Smooth TV and binarity encourage simpler patterns, but do not guarantee manufacturability. BinaryRules optionally cap perimeter, morphological opening removals and closing additions. Binary refinement chooses a feasible initial binary candidate using the training loss only, then tests gradient-ranked tile flips, accepting only exact decreases in the binary-mask smooth loss while enforcing caps. The experiment imposes perimeter <= twice the initial tile target perimeter; no morphology cap is imposed. Morphology is audited with symmetric square probes, not true DRC or shot count. Final topology checks are on printed patterns, not physical electrical connectivity.
- CorrectedMaskBackend separates the intended geometry from its corrected photomask, freezes the latter, and records its SHA-256 in process provenance. All other inherited backends and policies are unchanged.

## Experimental protocol

Two synthetic 64×64 layouts: inherited hierarchical GDSII active layer and a new elbow/rectangle fixture. Each is independently optimized; no layout generalization is claimed. Quadrupole illumination, sigma 0.7, angle 45 degrees, 193 nm wavelength, NA 0.75, 20 nm pixels, periodic boundary, fixed dose 1.6, zero etch bias. Tile size 2. Slope 18, TV 0.01, binarity 0.01, risk beta 15. Nominal Adam trains on (0 nm,1.0). Robust training uses focus {-120,0,120} nm and dose multipliers {.85,1,1.15}. Evaluation uses focus {-160,-80,0,80,160} nm and dose {.8,.9,1,1.1,1.2}; 24 of 25 evaluation corners are not training corners. The common nominal corner is included in reported all-corner metrics; separate held-out-only values are in JSON. Each gradient method uses 100 steps; GP uses 32 objective queries; binary refinement at most 160 additional queries. Counts, timings and search spaces differ, so this is not a controlled algorithm-efficiency comparison. Evaluated masks are binary, with exact inherited threshold and zero etch bias. Acceptance is >=90% IoU and no missing/split/merged/extraneous connected components. Deterministic corner coverage is not statistical yield.

## Results


### gds_hierarchy

| Method | Nominal IoU | Mean IoU (25) | Worst IoU | Pass | Mask perimeter |
|---|---:|---:|---:|---:|---:|
| tile_target | 70.81% | 68.27% | 63.07% | 0/25 | 220 |
| nominal_adam | 76.00% | 74.00% | 65.36% | 0/25 | 660 |
| robust_gd | 78.01% | 71.02% | 50.28% | 0/25 | 372 |
| robust_adam | 70.66% | 68.25% | 62.10% | 0/25 | 660 |
| robust_gp_ei | 70.81% | 68.27% | 63.07% | 0/25 | 220 |
| constrained_binary | 84.46% | 78.89% | 60.61% | 0/25 | 408 |

Directional finite-difference absolute errors: h=0.01: 1.075e-10, h=0.001: 9.945e-13, h=0.0001: 4.488e-13, h=1e-05: 9.886e-12, h=1e-06: 2.233e-10.
Independent ProcessEngine replay: 0.844559585492228, exactly matches nominal evaluation.

### synthetic_elbows

| Method | Nominal IoU | Mean IoU (25) | Worst IoU | Pass | Mask perimeter |
|---|---:|---:|---:|---:|---:|
| tile_target | 77.59% | 76.99% | 72.34% | 0/25 | 284 |
| nominal_adam | 92.02% | 87.70% | 81.67% | 5/25 | 624 |
| robust_gd | 90.23% | 87.76% | 82.09% | 10/25 | 464 |
| robust_adam | 91.27% | 88.23% | 83.72% | 9/25 | 616 |
| robust_gp_ei | 83.54% | 82.74% | 77.42% | 0/25 | 264 |
| constrained_binary | 95.84% | 90.53% | 80.37% | 15/25 | 508 |

Directional finite-difference absolute errors: h=0.01: 1.177e-09, h=0.001: 1.178e-11, h=0.0001: 2.690e-13, h=1e-05: 5.820e-12, h=1e-06: 1.274e-10.
Independent ProcessEngine replay: 0.958375634517767, exactly matches nominal evaluation.

### Interpretation

The GDSII constrained refinement improves nominal IoU and removes the two original merges, and improves mean corner IoU, but all 25 corners fail the joint acceptance criteria. Its worst corner is worse than both the tile baseline and nominal Adam. On the elbow layout it achieves 15/25 accepted corners, best mean and nominal IoU, but robust Adam has the best worst corner. GP-EI does not alter the final GDS binary mask and improves the elbow mask. Continuous loss improvements do not guarantee hard-mask improvements: robust Adam on GDS is a clear counterexample. The refinement selects the robust GD mask on both layouts, accepts 14 flips each, and stays within its hard perimeter limits (408 <=440 and 508 <=568). Perimeter caps and 40 nm tile constraint are illustrative; foundry rules, mask shot count, minimum physical linewidth/spacing and process calibration remain absent. The earlier MVP 0.3 best GDS result used a different mask parameterization and recipe including etch; use the same-release tile target for fairer comparison. No physical fabrication or electrical verification and no new RL policy.

## Verification and blockers

180 passed, two optional modules skipped (three Gymnasium tests and one gdstk test). Both dependency installation attempts failed due to no matching distribution in the runtime. All inherited executable tests pass. The original 6,000-episode benchmark is byte-identical. New tests cover 24 combinations of boundary, tile size, risk and SOCS rank for directional gradient verification; three directions each, absolute tolerance 2e-9. Additional tests cover optical equivalence, optimization, hard constraints, deterministic GP, binary refinement and corrected-mask engine integration. These validate discrete numerical implementation, not real manufacturing physics. CI remains unexecuted remotely.
