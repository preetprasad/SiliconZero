# SiliconZero — MVP 0.0.1 research foundation

An experimental open research environment for sequential semiconductor fabrication optimisation. This initial release is an **uncalibrated educational baseline**, not a scanner, a TCAD device solver, a physical manufacturing recipe or a claim of manufacturability.

## Run locally

```sh
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e '.[test]'
python -m pytest -q
python -m siliconzero.experiment --episodes 2000 --output results/smoke.json
```

The smoke experiment trains three independent tabular Q-learning policies on generated patterns and compares them with nominal, random, tuned fixed and simple feedback policies on the same 200 held-out seeds. The layout families are shared; this is not a held-out topology test. The numerical test suite checks analytic limiting cases, invariants, state transitions and reproducibility. It does not establish physical accuracy.

## Included

- Scalar coherent Fourier imaging with an ideal circular pupil and paraxial defocus, 193 nm educational track; periodic FFT boundary conditions. The grid is sampled in nm. Dose and resist threshold are relative, uncalibrated quantities.
- Threshold development and a signed lateral morphology proxy for etching; no material depth, etch plasma, chemistry, or electrical modelling.
- Two-step partial-observation control environment, stochastic hidden focus and dose drift, coarse area feedback, terminal IoU reward. Tabular Q-learning is not an optimal POMDP solver.
- Synthetic line, contact and corner patterns; no third-party dataset or code bundled.
- Recorded test results and smoke benchmark; [research plan](docs/research-plan.md), [source register](docs/sources.md).

## Results and limitations

The best rule-based feedback policy beats all three Q-learning seeds in this smoke run. This is a useful negative baseline, not a performance claim. Budgets are not equalised, the action set and distributions are illustrative and synthetic, and IoU does not establish connectivity or yield. No commercial calibration data are included. No external solvers have yet been installed or tested here. The benchmark is exploratory; freeze a new test suite before further tuning.

## Next implementation gate

MVP 0.1: introduce a typed process/observation interface with explicit units and provenance, separate immutable configuration from hidden disturbances, formalise the Gymnasium API, add topology/connectivity checks and process-window evaluation, and independently cross-check optical results against OpenILT or analytic examples. Only then add neural RL.

No remote repository has been created or modified. Review licensing before publication; upstream projects must retain their respective licenses and notices.
