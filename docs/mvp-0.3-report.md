# MVP 0.3 — Computational optics

Release 0.3.0. Scope: forward thin-mask optical imaging, not EUV machine simulation. Prior modules and historical experiment files retained, except package version and opt-in backend configuration in provenance. Default backend and original learning algorithm unchanged.

## Formulation and conventions

Let M be complex mask amplitude, F its discrete Fourier transform and H the scalar projection pupil. Spatial frequencies are in cycles/nm; source point s is expressed in units of NA/lambda. Each source point shifts the pupil by +s in the mask frequency domain. For normalized nonnegative source weights w, the discrete Abbe result is

I(x) = sum_s w_s |IFFT(F H_s)(x)|^2, H_s(f)=H(f+s).

Define A[s,f] = sqrt(w_s) H_s(f). The Hopkins transmission cross-coefficient T[f,g] = sum_s A[s,f] conj(A[s,g]). The explicit implementation uses I(x)=sum_fg B_x[f] T[f,g] conj(B_x[g]), where B_x[f] includes the mask spectrum, spatial phase and inverse FFT normalization. It is deliberately capped at 256 padded pixels because it constructs a dense TCC. The SOCS implementation instead computes the Hermitian source-space Gram matrix A A^H and its eigenvectors U, producing weighted kernels K=U^H A. A unitary rotation preserves the sum of squared coherent fields, hence all source modes reproduce the discrete Abbe model. Truncation drops nonnegative intensity contributions without renormalizing. The retained eigenvalue sum fraction describes the TCC trace, not image-specific error. The implementation avoids a frequency-by-frequency TCC for SOCS, but its dense source stack and eigensolver remain limited in scale.

Pupil radius is normalized by NA/lambda. Support is inner_radius <= rho <=1. Amplitude attenuation is exp(-apodization*rho^2). Aberration phase is 2*pi times the wave sum astigmatism*(x^2-y^2)+coma*(3*rho^2-2)*x+spherical*(6*rho^4-6*rho^2+1); these are unnormalized, x-oriented polynomials rather than RMS-normalized Zernike coefficients. Paraxial defocus uses -pi*lambda*focus*|f+s|^2 in physical frequency coordinates. No vector polarization, mask 3D, spectral bandwidth, refractive-index stack, stochastic resist, calibrated tool response or electromagnetic solver. Unit incident source weights, no image-based intensity normalization. For an obscured/apodized pupil, clear-mask transmission may be below one.

Disk/annular quadrature uses equal-area radial midpoint samples and uniform angular midpoint samples. Dipole/quadrupole use ideal point poles, not finite-width poles. All sources limited to normalized radius <=1, with up to 1024 points and 8 million source-grid elements. Sampling condition is pixel <= lambda/(4*NA), allowing intensity bandwidth up to 2*NA/lambda. This does not prevent aliasing of unresolved mask geometry. Periodic FFT boundaries are explicit. Zero mode pads with opaque exterior and crops, leaving finite periodic wraparound; pad sensitivity is measured rather than assumed absent. Grid uses [row=y,col=x]. Backend provenance includes source points, pupil, boundary, padding, method and rank, so configuration changes alter input hashes.

## Validation

Analytical tests: coherent legacy equivalence at three focal positions; clear and opaque fields; passed/rejected sinusoidal diffraction orders; off-axis order selection; weighted source superposition; translation equivariance; pupil support; explicit padding equivalence; bandlimited grating refinement. Numerical cross-checks: Abbe versus dense TCC versus full-rank SOCS on complex, aberrated, rectangular inputs at multiple focus and boundary settings; SOCS truncation monotonicity, reuse and immutable compiled arrays. Engine/provenance integration, invalid-input tests and all inherited tests executed.

132 passed, 2 optional modules skipped (Gymnasium, gdstk), up from 93 core passes. Independent dependency install retries both failed: no matching distributions available from the execution environment. CI retains optional dependency setup; remote CI has not run. Original 6,000-episode benchmark reproduced byte-for-byte, including all previous control comparisons. No new RL policy was trained.

## Experiments

All numerical experiment data, exact parameters, runtime medians and layout recipe results are in `results/mvp03/optics.json`. The input is the prior generated synthetic GDSII fixture, 64x64 pixels at 20 nm, 193 nm wavelength and NA 0.75. For formulation equivalence and convergence studies, use focus 80 nm, annulus 0.2–0.8, and aberrations astigmatism 0.04, coma 0.03, spherical 0.02 waves. For recipe comparison use ideal pupils, nominal focus and the six source choices recorded in the result file. These are separate experiments.

Full-rank SOCS vs Abbe maximum absolute intensity difference 4.44e-16; explicit TCC on 9x11 complex mask agrees with Abbe and SOCS within 1.95e-16. This is mathematical implementation consistency, not physical accuracy validation. With 36 source samples, rank 8 retains 89.87% of the trace and gives 2.23% relative L2 intensity error for this layout. Rank 24 retains 97.87% and gives 0.54% error. Timing comparisons are local, noisy and include separate compilation and imaging times; no production speedup is claimed.

Source sampling refinement (relative L2 error vs finite 576-point reference): 8 points 5.79%, 36 points 1.94%, 96 points 1.10%, 192 points 0.77%, 384 points 0.41%. Reference self-error is zero by construction. Padding refinement against 128-pixel guard reference: periodic 19.86%, 8 guard pixels 4.01%, 16 4.85%, 32 2.66%, 64 0.435%, 96 0.889%. Nonmonotonic behavior is expected with changing Fourier sampling and sharp pupil edges; no proven convergence rate. Analytic periodic grating agrees within 5e-16 maximum absolute error across 40,20,10,5 nm pixel spacing. This does not imply arbitrary binary shapes are resolved.

| Illumination | Best nominal IoU | Worst of 25 corners | Nominal merged components | Passed corners |
|---|---:|---:|---:|---:|
| Legacy | 61.28% | 47.53% | 2 | 0 |
| Coherent | 61.28% | 47.53% | 2 | 0 |
| Disk | 70.50% | 50.91% | 2 | 0 |
| Annular | 70.28% | 48.78% | 2 | 0 |
| X dipole | 61.25% | 49.43% | 2 | 0 |
| Quadrupole | 70.62% | 43.84% | 0 | 0 |

All 15 fixed exposure/etch recipes evaluated for each source; best nominal IoU chosen then assessed at 25 focus/dose corners. 90 nominal recipe evaluations + 150 process corners. Quadrupole is nominally strongest and has no component discrepancy at nominal settings, but its worst corner is worse than the legacy recipe. No robust manufacturing result. Threshold >=0.90 IoU and no component discrepancies; deterministic corners are not statistical yield. Single synthetic layout, no independent optical benchmark or electrical verification. Do not infer a preferred real scanner configuration from these results.

## Reproduction

From the project root: `OPENBLAS_NUM_THREADS=1 python -m pytest -q -rs`; `OPENBLAS_NUM_THREADS=1 python -m siliconzero.optics_demo`; `OPENBLAS_NUM_THREADS=1 python -m siliconzero.experiment --episodes 2000 --output results/mvp03/legacy-replay.json`. Compare to `results/mvp02/legacy-replay.json`. Numerical metrics are deterministic in the tested environment, timings are not. Dependency limitations and synthetic models remain explicit. Next: MVP 0.4 numerical inverse optimisation with continuous mask parameterisation, adjoint gradients verified by finite differences, strong non-RL baselines and robust corner objectives.
