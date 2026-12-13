# SiliconZero research plan

Survey cut-off: 14 December 2026. Scope: targeted literature and public project survey, not a systematic review or a full code audit. See `sources.md`.

## Problem definition

Given a target layout and technology profile, discover a legal sequential control policy that maximises the probability of meeting geometric and electrical specifications under process variation and resource constraints. A perfect nominal image is not the target. Physical manufacturability requires calibrated models and experimental validation not available in MVP 0.

### Hypotheses

H1 feedback policies improve robustness over fixed recipes; H2 joint control across process stages improves on stage-wise optimisation; H3 electrical feedback improves functional pass rate over geometric feedback; H4 multi-fidelity models improve sample efficiency at controlled error; H5 hierarchical policies improve scale; H6 uncertainty-guided experiments reduce expensive solver evaluations. These are open hypotheses, not claims of priority.

### Scope decisions

A: EUV imaging/ILT with 13.5 nm light and independent benchmark models. B: generic mature planar CMOS process-to-device modelling with open PDK references. A real SKY130 fabrication recipe is not supplied by the PDK. ASAP7 is predictive only. Initial 193 nm scalar optics are an educational baseline, not an exact model of either a SKY130 process or EUV. Do not silently mix technology profiles.

## Architecture

1. Layout: GDSII/OASIS adapter, technology/layer map and raster/vector conversion; target and recipe hashes.
2. Physics: optical forward simulator -> resist -> topography -> dopant fields -> meshing -> device PDE -> compact model -> circuit evaluation. Each adapter returns state, error/uncertainty, provenance, units, solver status and cost; invalid states cannot be silently accepted.
3. Environment: hidden true wafer/material/tool state, observable inspection outputs, legal stage-specific actions, process graph and budget. No agent control over sampled disturbances, solver fidelity used for final score, targets or scoring. Explicit reset/step termination vs truncation. Irreversible operations cannot be undone unless an actual rework operation is modelled.
4. Learning: random/fixed/feedback controls, exhaustive small search, Bayesian optimisation, gradient-based ILT, then Q-learning/PPO/SAC. Offline IQL only when valid logged transitions exist. Hierarchical or multi-agent control only when evidence warrants complexity.
5. Verification: independent solver or higher-fidelity model; topology/DRC/LVS and SPICE electrical gates; statistical robustness and uncertainty; no claims of real yield without calibration.
6. Experiment tracking: versioned configurations, pinned dependencies, environment and policy seeds, solver evaluation count, runtime, artifact hashes, replayable logs, train/validation/test separation.
7. Portfolio UI: read-only published experiment replay first, on-demand bounded simulation jobs second. No invented metrics; label synthetic, calibrated and measured separately.

## Research protocol

Use common held-out disturbances across policies. Split by original design or topology (not neighbouring tiles), by process distribution and by node where appropriate. Train and tune on train/validation only. Report multiple seeds, paired bootstrap confidence intervals, mean/median/worst-tail metrics, constraint violation rate, simulator calls and wall time. Compare non-RL methods with the same observations, constraints and total simulator budget. Include stage-wise vs joint, feedback vs open-loop, surrogate vs direct solver, geometry-only vs electrical reward, disturbance/no-disturbance ablations. Use a separate final verifier not optimised by the policy. Treat solver nonconvergence as a tracked failure, never a good outcome.

Hard gates: valid process sequence, legal parameters, no unintended shorts/opens, electrical and reliability thresholds for the declared technology. A reward cannot compensate for hard-gate violations. Candidate objective: probability of joint pass across sampled disturbances; conditional cost and performance, uncertainty penalties and lower-tail robustness. Report IoU/L2, EPE, PVB, CD, LER/LWR, MRC, connected components, device I-V/Vth/Ion/Ioff/subthreshold slope, circuit truth tables, power and delay where relevant. Avoid interpreting pixel IoU as yield. For zero observed failures in N independent trials, the one-sided 95% upper failure bound is 1-0.05^(1/N), approximately 3/N. Correlated trials require different statistical treatment.

## Roadmap (gate-driven)

| MVP | Deliverable | Exit gate |
|---|---|---|
| 0.0 | Executable coherent imaging and two-stage learning smoke test | Analytic numerical checks and negative baselines recorded |
| 0.1 | Contracts, Gymnasium interface, topology and metrics | deterministic replay, invalid-action tests, independent optical cross-check |
| 0.2 | GDS imports and technology profiles | units and geometry round-trip, layer mapping |
| 0.3 | Partial coherence and process corners | compare independent reference images, convergence |
| 0.4 | Fixed, gradient and Bayesian optimisation baselines | budget-matched evaluation |
| 0.5 | LithoBench adapter | documented license, design-group split, published baseline reproduction |
| 0.6–1.0 | RL lithography benchmark | locked holdout, seed variability, failure analysis |
| 1–2 | ViennaPS process adapter, cross-stage geometry | analytic growth/removal and geometry convergence |
| 2–3 | DEVSIM device adapter and generic planar MOSFET | junction analytic checks, I-V and mesh convergence |
| 3–4 | Process-to-device and inverter | electrical response to actual generated geometry, truth table |
| 4–5 | Joint control and multi-fidelity | equal-budget cross-stage ablation |
| 5–6 | NAND, ring oscillator, standard-cell library | circuit metrics and independent DRC/LVS |
| 6–7 | Hierarchical agents and active learning | measurable benefit over single policy |
| 7–8 | Small ALU or RISC-V block using hierarchical abstraction | RTL-to-layout and circuit verification |
| 8–9 | Robustness, independent data and verifier | uncertainty and held-out shift tests |
| 9–10 | Reproducible public benchmark and portfolio | packaged artifacts, research report, honest limitations |

### Risk register

- Missing process measurements: keep profile assumptions explicit; validate against published experiments and seek lab collaboration, never label a simulator a calibrated digital twin prematurely.
- Reward hacking: independent verifier, topology constraints, stage legality, no disturbance control.
- Simulation expense: cached expensive evaluations, reduced-order models, adaptive fidelity, benchmark total solver calls. Test laptop first; GPU/HPC later.
- Integration mismatch: coordinate/unit conventions, mesh/material mappings, provenance, solver failures, round-trip tests.
- Research overlap: audit closest papers and recent repositories, compare actual implementation and evaluation before claiming novelty.
- Licenses and reproducibility: check code and dataset licenses separately; pin commits and record environment. No third-party files copied in MVP 0.
