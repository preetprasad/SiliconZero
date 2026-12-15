# Initial source register

Public primary papers, project documentation and repositories consulted or identified in the survey; project README claims are not independent validation. Full implementation audit and license compatibility review are pending.

| Source | URL | Use / caution |
|---|---|---|
| LithoBench, NeurIPS 2023 | https://papers.nips.cc/paper/2023/hash/604b9fa9e1c16284e6517d923cf9ff20-Abstract-Datasets_and_Benchmarks.html | benchmark, synthetic reference outputs |
| OpenILT, ASICON 2023 | https://ieeexplore.ieee.org/document/10396314/ | independent forward and inverse baseline |
| OpenILT code | https://github.com/OpenOPC/OpenILT | candidate adapter |
| OpenFuILT | https://github.com/OpenOPC/OpenFuILT | full-chip boundary and distribution |
| LithoGRPO, ICML 2026 | https://proceedings.mlr.press/v306/lai26f.html | generative RL benchmark |
| ARLO, Scientific Reports 2026 | https://www.nature.com/articles/s41598-026-43555-z | mask RL, shot count trade-off |
| Physics-guided ILT RL, Optics Express 2025 | https://doi.org/10.1364/OE.572245 | structured actions |
| Multi-stage etching offline RL, 2026 | https://doi.org/10.1016/j.mssp.2026.110640 | cross-step control; proprietary calibration |
| STwinner | https://www.sciencedirect.com/science/article/pii/S2666998625003394 | calibrated TCAD plus neural operators |
| Distributional SAC CMP | https://ieeexplore.ieee.org/document/10878415/ | virtual metrology and run-to-run control |
| ViennaPS | https://viennatools.github.io/ViennaPS/ | level-set topography and process solvers |
| ViennaPS paper | https://doi.org/10.1016/j.softx.2025.102453 | numerical foundations |
| euvsimulator | https://github.com/Flowbudget/euvsimulator | optical/resist candidate; maturity audit needed |
| OpenLithoHub | https://github.com/OpenLithoHub/OpenLithoHub | workflow candidate; maturity audit needed |
| OpenTCAD | https://github.com/abhineet-agarwal/opentcad | process/device glue candidate; maturity audit needed |
| DEVSIM | https://devsim.org/introduction.html | finite-volume PDE device simulation |
| DEVSIM MOSFET | https://github.com/devsim/devsim_3dmos | published example |
| Process Emulator | https://github.com/hdkwak/processemulator | voxel-based educational reference |
| TCAD-Simulator | https://github.com/FonaTech/TCAD-Simulator | process UI and recipe reference |
| PySCFabSim | https://prosysscience.github.io/PySCFabSim-release/ | factory logistics, not physical fabrication |
| SKY130 | https://skywater-pdk.readthedocs.io/en/main/ | design rules/electrical reference, not full recipe |
| ASAP7 | https://asap.asu.edu/ | predictive design kit, not manufacturable |
| OpenROAD | https://openroad.readthedocs.io/en/latest/main/README.html | RTL-to-layout, not physical fabrication |
| ASML Rayleigh | https://www.asml.com/en/technology/lithography-principles/rayleigh-criterion | optical scaling |
| ASML sources | https://www.asml.com/en/technology/lithography-principles/light-and-lasers | EUV vs DUV distinction |
| UCI SECOM | https://archive.ics.uci.edu/dataset/179/secom | sensor/pass-fail data; not intervention logs |
| Synopsys Sentaurus | https://www.synopsys.com/manufacturing/tcad/process-simulation.html | commercial reference |
| Silvaco Victory Process | https://silvaco.com/products/manufacturing/tcad/victory-process/ | commercial process-to-device precedent |
| Lam SEMulator3D | https://www.lamresearch.com/product/semulator3d/ | commercial integrated virtual fabrication |
| Stable Baselines3 | https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html | future RL environment contract |

## MVP 0.1 implementation references

- Farama Foundation, Gymnasium Env API: https://gymnasium.farama.org/main/api/env/ (reset/step semantics; accessed 2026-12-14).
- Farama Foundation, custom environment guide: https://gymnasium.farama.org/main/tutorials/gymnasium_basics/environment_creation/ (seeding and observation copies; accessed 2026-12-14).

## MVP 0.2 geometry references
- GDSII format grammar and AREF/STRANS semantics: https://boolean.klaasholwerda.nl/interface/bnf/gdsformat.html (accessed 2026-12-14).
- Calma array coordinate convention: https://ftp.artwork.com/gdsii/gdsii/page6.htm (accessed 2026-12-14).
- Shapely predicate definitions: https://shapely.readthedocs.io/en/stable/predicates.html (accessed 2026-12-14).
- gdstk units and precision: https://heitzmann.github.io/gdstk/gettingstarted.html (accessed 2026-12-14).
These are implementation references, not evidence of industrial process accuracy or external interoperability.

## MVP 0.3 optical formulations (accessed 2026-12-14)
- Abbe/Hopkins unified formulation, PIER 185: https://www.jpier.org/issues/volume.html?paper=26031208 — numerical cross-model verification and discretization differences.
- Recent advances in computational lithography technology: https://link.springer.com/article/10.1007/s44275-025-00032-5 — Abbe source integration, Hopkins TCC and physical limitations.
- Computational optical lithography systems: https://onlinelibrary.wiley.com/doi/10.1002/9780470618943.ch2 — partially coherent imaging and SVD-based approximations.
- Open-access partially coherent imaging formulation: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0192937 — source shifts and TCC representation.
These references inform the mathematics; they do not validate the new implementation against measured scanner data. No external code or calibrated kernels were imported.

## MVP 0.4 methodological notes

The discrete adjoint is derived directly from the MVP 0.3 Fourier transfer model and checked by central directional differences, not calibrated against measured data. Adam follows Kingma and Ba, *Adam: A Method for Stochastic Optimization* (2014), https://arxiv.org/abs/1412.6980. GP expected improvement follows the standard Gaussian predictive improvement formulation (Jones, Schonlau and Welch, *Efficient Global Optimization of Expensive Black-Box Functions*, 1998, https://doi.org/10.1023/A:1008306431147). These are methodological references, not a claim of reproduction of either paper's experiments.

## MVP 0.5 external conventions (accessed 2026-12-14)
- LithoBench, NeurIPS 2023: https://proceedings.neurips.cc/paper_files/paper/2023/hash/604b9fa9e1c16284e6517d923cf9ff20-Abstract-Datasets_and_Benchmarks.html — dataset and benchmark scope.
- Upstream instructions: https://github.com/shelljane/lithobench — subset names, official data archive and workflow.
- Native data loader: https://raw.githubusercontent.com/shelljane/lithobench/main/lithobench/dataset.py — PNG/GLP stem pairing and role conventions. SiliconZero intentionally rejects missing pairs rather than silently intersecting them and preserves native size.
- OpenILT: https://github.com/OpenOPC/OpenILT — reference implementation.
- https://raw.githubusercontent.com/OpenOPC/OpenILT/main/pyilt/evaluation.py — binary L2 sum, two-image PVB, native EPE sparse probes. Our raster edge-midpoint distance metric is NOT that EPE count.
- https://raw.githubusercontent.com/OpenOPC/OpenILT/main/pylitho/exact.py and https://raw.githubusercontent.com/OpenOPC/OpenILT/main/config/lithosimple.txt — external forward API and nominal/maximum/minimum corner order.
These public sources informed original adapter code; no downloaded LithoBench data, external code or kernel assets were executed in this environment.

## MVP 0.6 sources (accessed 2026-12-14)

- imec, [Imec pushes the limits of EUV lithography single exposure for future logic and memory applications](https://www.imec-int.com/en/imec-magazine/imec-magazine-march-2018/imec-pushes-the-limits-of-euv-lithography-single-exposure-for-future-logic-and-memory-applications), March 2018. Background on stochastic failures and roughness; does not calibrate our proxy.
- [Unraveling the relative impact of material and optical stochastic effects on EUV LWR](https://www.nature.com/articles/s41598-025-29021-2), Scientific Reports (2025). Distinguishes material and optical effects; motivates separate threshold and shot-noise streams. No parameter fit or reproduction claimed.
- NIST/SEMATECH e-Handbook, [Confidence intervals for proportions](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). Wilson score interval formula and motivation. No experimental validation of the simulator implied.

## MVP 0.7 — RL algorithm references (canonical literature)

- Mnih et al. (2015), Human-level control through deep reinforcement learning. https://doi.org/10.1038/nature14236 — replay, target network and DQN.
- Schulman et al. (2017), Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347 — clipped categorical policy objective. This release uses two-step Monte Carlo advantages, not GAE.
- Haarnoja et al. (2018), Soft Actor-Critic. https://arxiv.org/abs/1801.01290 — deferred continuous-action method; no implementation claim.

## MVP 0.8 — constrained and tail-risk objectives

- Rockafellar and Uryasev (2000), Optimization of Conditional Value-at-Risk, https://doi.org/10.21314/JOR.2000.038 — quantile/shortfall representation, adapted to lower-tail reward.
- Achiam et al. (2017), Constrained Policy Optimization, https://proceedings.mlr.press/v70/achiam17a.html — CMDP motivation. Our implementation uses projected primal-dual PPO, NOT the CPO algorithm or its guarantees.
- Schulman et al. (2017), https://arxiv.org/abs/1707.06347 — inherited clipped policy objective.
The sensor, distribution ranges, constraints and training hyperparameters are illustrative engineering choices, not experimentally calibrated settings.

## MVP 1.0 control context
- UCSB Nanofab: https://wiki.nanofab.ucsb.edu/wiki/Lithography_Calibration_-_Analyzing_a_Focus-Exposure_Matrix (focus/exposure process-window methodology).
- SEMI: https://www.semi.org/en/changes-and-challenges-abound-multi-patterning-lithography (scanner focus/overlay corrections). These sources support control categories, not the illustrative numerical bounds or any physical calibration.

### MVP 1.6 development context
- Chris A. Mack, *Photoresist Development*, in Fundamental Principles of Optical Lithography (2007), https://onlinelibrary.wiley.com/doi/10.1002/9780470723876.ch7 — physical context for dissolution-rate kinetics. The implemented normalised Hill law and independent vertical-column model are illustrative, not a calibrated or complete Mack model.
- A new approach to determine development model parameters by employing the isotropy of the development process (2017), https://www.sciencedirect.com/science/article/abs/pii/S0167931717300436 — parameter-identification context; no experimental data imported.
