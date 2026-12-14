# SiliconZero MVP 0.1 — Engineering release report

## Scope and acceptance gates

| Gate | Result | Evidence |
|---|---|---|
| Preserve legacy optics, threshold resist, etch and Q-learning | Pass | Original 12 tests and full benchmark byte-identical |
| Versioned, unit-explicit state and action contracts | Pass | Schema 1.0, validation tests |
| Separate hidden disturbances and policy observations | Pass (core) | Observation isolation tests; private provenance separated |
| Backend substitutability | Pass | Injected backend and invalid-output tests |
| Gymnasium API adapter | Implemented, unverified | Dependency unavailable; checker + 2 additional tests supplied |
| Topology/connectivity proxies | Pass | Merge, split, missing, extraneous, empty/exact tests |
| Process-window verification | Pass | Deterministic Cartesian sweep and nonmutation test |
| Independent analytic optical check | Pass | Closed-form sinusoidal amplitude grating with defocus |
| Comparison against OpenILT | Deferred | No external solver installed; analytic alternative exercised |
| Reproducibility and documentation | Pass | Manifests, hashes, raw outputs and tests |

The core is verified; the complete MVP release gate remains conditional on Gymnasium integration tests passing in an environment with the optional dependency installed. CI is supplied but has not run remotely.

## Architecture and dependency direction

`physics.py` holds the original equations; `sampling.py` holds the original seeded generator. `contracts.py` defines the unit and shape contracts (uses existing Optics). `core.py` implements the process lifecycle with a backend protocol and delegates to physics. `gym_env.py` adapts core to Gymnasium without making Gym a dependency of the core. `verification.py` and `provenance.py` are privileged research utilities; `demo.py` generates a reproducible report. `experiment.py` remains the legacy training benchmark and is not used by the new core.

## Scientific contracts

Grid coordinates are row/column = y/x. Square pixel pitch, focus and wavelength are in nanometres. NA and dose multiplier are dimensionless; etch bias is a signed pixel count, not depth. The educational default uses 64x64 pixels at 20 nm pitch, 193 nm wavelength, NA 0.75, relative threshold 0.35. The source is an ideal scalar coherent pupil with periodic FFT boundaries; the morphology proxy uses SciPy's default four-connected structuring element and zero exterior. This is not a calibrated optical or material model. The scenario generator only supplies 64x64 synthetic layouts; custom Scenario objects support other shapes with compatible grid/optics. The target is also the amplitude mask in this F0 version. No separate mask optimisation exists.

`ProcessConfig` is immutable; `Scenario` contains a binary target, family, seed and private disturbance. `WaferState` holds intensity, opening, final geometry and actions with stage-consistency validation. Array snapshots use immutable bytes backing. `ExposureAction` and `EtchAction` validate discrete action indices. `PhysicsBackend` is a structural protocol with image/develop/etch methods; all outputs are validated at state boundaries. Backends should be deterministic and stateless for a given set of inputs; process-window sweeps reuse the backend object and do not guarantee isolation for arbitrary stateful third-party backends.

The process state machine is EXPOSURE -> ETCH -> COMPLETE. Exposure returns zero reward, and etch returns terminal IoU. Invalid actions do not advance the core. No time limit exists, hence truncated is always false. The policy sees family, stage, previous exposure index and binned area metrology only. It does not receive the seed, true focus, dose drift, target geometry or intensity. This is a partial-observation environment; tabular Q-learning is only a baseline, not an optimal POMDP solution.

### Gym adapter

Action space MultiDiscrete([5,3]), observation space MultiDiscrete([3,3,6,8]). The observation encoding is `[stage, family, exposure_index_or_5, area_bin_or_7]`. Area bins use edges [0.65,0.85,0.95,1.05,1.15,1.35]. At each stage only its relevant action coordinate affects the environment. This deliberately avoids invalid masked actions while introducing action redundancy; later algorithms may prefer explicit stage-specific heads. Reset uses Gymnasium's seeded RNG to draw a scenario seed; this makes seeded Gym runs deterministic but does not equate Gym reset seeds to legacy scenario seeds. The adapter follows the documented 1.x API: https://gymnasium.farama.org/main/api/env/ and https://gymnasium.farama.org/main/tutorials/gymnasium_basics/environment_creation/. Package installation attempts (including direct wheel download) failed in the execution environment. No simulated/mock Gymnasium checker result is claimed.

## Verification and process-window design

Use independent four-neighbour raster connected-component labelling and overlap correspondence to flag missing target components, split target components, merged printed components and extraneous printed components. These are topology proxies on a single layer, not electrical nets, LVS, DRC, EPE, CD or roughness. IoU remains the legacy reward for comparability; the separate acceptance gate uses IoU plus zero component discrepancies. The gate is an illustrative researcher-selected threshold, not an industry specification.

For seed 42, a fixed dose 1.6 and etch bias 0 were tested across focus offsets [-160,-80,0,80,160] nm and dose multipliers [0.8,0.9,1.0,1.1,1.2]. The strict gate uses IoU >= 0.90 and no component discrepancies. The actual seed-42 single scenario IoU was 0.862453531598513 (148 mismatched pixels, 32 missing and 116 extra), with 3 target and 3 printed components and no flagged component discrepancy. No corner passed the strict gate (0/25); worst IoU 0.6498599439775911. These are deterministic illustrative corners, not statistically representative yield or real chip performance. They are not a new trained policy result.

## Reproducibility

The manifest stores schema/model identifiers, input parameters, seed, layout hash, hidden disturbance, units, action indices, input/run hashes, final raster hash and software environment. Hashes are canonical JSON SHA-256 for the inputs and action choices, and SHA-256 of C-order raster bytes for the patterns. Hashes are identifiers, not signatures or proof of correctness. The run hash does not capture backend source or version beyond its model ID, or software versions (recorded separately); custom scenarios need their original layout arrays to replay. Only privileged experiment reports should expose seed/disturbance. Never include those fields in policy observations or online info.

## Validation results

- 54 tests passed, including the original 12; 42 additional core tests. One optional test module skipped (three Gym tests not collected).
- Exhaustive comparison of 15 recipes on each of six scenario seeds (90 rollouts) against legacy engine: exact intensity, opening, output and terminal reward parity.
- Full legacy benchmark replay: 3 x 2,000 Q-learning episodes, 200 held-out scenarios per method; byte-identical original and replay JSON. The area-feedback baseline still leads at 72.92% mean IoU.
- Analytic sinusoidal imaging check with independent closed-form DC and first diffraction orders, tolerance 1e-12.
- No new RL training claim beyond the exact legacy rerun. No physical or electrical validation and no external solver cross-check.

## Next: MVP 0.2 — semiconductor geometry

First run the optional Gymnasium checker and tests in a connected environment. Then implement technology-neutral layered geometry, explicit coordinates and units, GDSII import through a reviewed library, hierarchy and transforms, deterministic polygon rasterisation, layer mapping and synthetic fixture generation. Acceptance: known-area polygon tests, roundtrip/hierarchy checks, no loss of legacy behavior, geometry-to-optics interface tests, and documented library licensing. Do not introduce neural RL until stronger geometry, optical benchmarks and held-out evaluation are in place.
