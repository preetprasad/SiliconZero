# SiliconZero — MVP 0.5 (0.5.0)

Cumulative computational lithography research platform. This release adds a strict LithoBench-format loader, integrity manifests, original-design grouped splits, raster lithography metrics, an opt-in OpenILT adapter, and a forward-equivalent-budget comparison. **No actual LithoBench samples or OpenILT execution results are included.** The supplied data are explicitly generated synthetic fixtures, not industry data.

## Quick start

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,gym,interoperability]'
python -m pytest -q -rs
OPENBLAS_NUM_THREADS=1 python -m siliconzero.benchmark_demo
```

If optional integrations cannot be installed, use `.[test]`; the core tests run without Gymnasium or gdstk. For actual OpenILT, install its dependencies in the same Python environment, use a trusted checkout with kernel assets, and set `SILICONZERO_OPENILT_ROOT=/absolute/path/to/OpenILT` when running pytest. Never execute an untrusted checkout or load untrusted PyTorch kernel assets.

## Actual LithoBench data (not included)

Obtain the archive from the [upstream instructions](https://github.com/shelljane/lithobench#download-the-dataset). Extract it into a trusted local directory after reviewing the archive. The root must be the subset directory, containing `glp/`, `target/`, and `pixelILT/` for mask optimisation. Simulation tasks use `pixelILT/`, `litho/`, and `printed/` (or `resist/` for soft simulation). Files are paired by stem; no automatic resizing or silent intersection. GLP is retained as opaque bytes, not parsed. Supply the actual physical pixel pitch in nanometres; do not guess it from dimensions. `design-map.json` must map each stem to its verified original design ID, not a unique tile ID or guessed filename prefix. If provenance is unavailable, omit the map and use ingestion only; grouped splitting will fail closed.

```sh
python -m siliconzero.dataset_cli manifest --root /path/to/MetalSet \
  --subset MetalSet --pixel-nm 1 --design-map /path/to/design-map.json \
  --manifest manifest.json
python -m siliconzero.dataset_cli verify --root /path/to/MetalSet --manifest manifest.json
python -m siliconzero.dataset_cli split --root /path/to/MetalSet --manifest manifest.json --output split.json
```

The `1` nm above is illustrative, only use if verified for your source. Optional `--checksums` accepts a trusted JSON mapping of relative path to SHA-256 for the exact selected task files. Without this, a manifest establishes a local snapshot, not upstream authenticity. To evaluate a reference mask with upstream optics (no resize):

```sh
python -m siliconzero.dataset_cli openilt --root /path/to/MetalSet \
  --manifest manifest.json --sample SAMPLE_STEM --openilt-root /path/to/OpenILT \
  --upstream-epe --output external.json
```

Omit `--upstream-epe` if upstream EPE dependencies are unavailable; the adapter still returns local raster metrics for the actual external output. Upstream EPE uses native pixel coordinates; use the matching native pitch/protocol. The adapter records configuration, source and kernel hashes; it fails on missing/incompatible external code rather than substituting SiliconZero. **Actual execution is pending.**

## Equal-budget evaluation

```sh
python -m siliconzero.benchmark_demo --root /path/to/subset --manifest manifest.json --output results/custom/benchmark.json
```

The default deterministic design split uses seed 42. The local scalar inverse solver has the inherited source-grid memory limit and requires even-sized arrays for the two-pixel tiles. Large native images may exceed that limit; no implicit crop or rescale is performed. Use a documented, physically consistent, separately manifested subset or crop if needed. This is not a calibrated LithoBench optical model and does not claim canonical scores.

The built-in demo uses 20 generated tiles grouped into 10 designs, 4 test tiles, 24 optimisation runs and 4 no-optimisation baseline runs. Each optimisation uses 40 forward-equivalent units. Local EPE is a symmetric nearest raster-edge-midpoint estimate, not the native OpenILT sparse normal-probe violation count. PVB supports both named two-corner disagreement and the all-corner variation envelope.

See `docs/mvp-0.5-report.md`, `results/mvp05/benchmark.json`, `benchmark.npz`, `manifest.json`, `split.json`, `tests.txt` and `dependency-attempt.txt`. Earlier API documentation and experiments remain in archived READMEs and release directories. All previous commands remain available.
