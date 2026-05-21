# Accuracy Validation (LP4)

This document defines the LP4 scientific validation scope for `Particle-Track-Building`.

## Objectives

- Validate brancher behavior against fixed synthetic benchmark events.
- Compare algorithmic branchers against baseline comparators.
- Stress-test numerical stability and kernel consistency.
- Produce reproducible scorecards and artifacts on every validation run.

## Validation Command

Run the complete LP4 validation suite:

```bash
make validate
```

Run a faster smoke-sized pass:

```bash
python -m validation.run --quick
```

Artifacts are written to `validation/artifacts/`:

- `scorecard.csv`
- `sensitivity.csv`
- `stability.csv`
- `calibration.csv`
- `kernel_consistency.csv`
- `summary.md`

## Benchmarks and Ranges

Benchmark definitions live in `validation/benchmarks.json` and include:

- Fixed event generation parameters (layers, candidate density, noise, clutter, seed).
- Expected ranges for `mse`, `recall`, and `precision`.

These ranges are used as envelope checks in scorecards and reported in `summary.md`.

## Baseline Comparators

LP4 includes three baseline comparators:

- `random_baseline`: random hit assignment per layer.
- `nearest_neighbor_baseline`: geometric nearest-neighbor continuation.
- `ekf_baseline`: current EKF brancher with conservative settings.

Branchers are expected to meet or exceed baseline behavior under the benchmark envelopes.

## Sensitivity Sweeps

LP4 sensitivity sweeps cover:

- Measurement noise (`noise_sigma`).
- Gate threshold (`gate_multiplier`).
- Layer sparsity (candidate density scaling).

Results are captured in `sensitivity.csv` and summarized in `summary.md`.

## Numerical Stability and Calibration

LP4 checks:

- Singular/near-singular covariance handling through `factor_S`, `chi2_batch`, and `kalman_gain`.
- Uncertainty calibration by comparing empirical gate acceptance to chi-square expectations.
- NumPy vs Numba consistency for EKF kernels.

## Model Assumptions

Current branchers and validation workflow assume:

- Constant longitudinal magnetic field (`B_z`).
- Isotropic Gaussian measurement noise model.
- Layer surfaces are idealized disks/cylinders.
- Seed initialization from three ordered seed points.

## Known Failure Modes

Known areas where accuracy can degrade:

- Incorrect geometry or layer-surface definitions.
- Very sparse layers and high clutter overlap.
- Persistent hit denial causing under-constrained branch growth.
- Extreme covariance degeneracy beyond jitter/eigen-floor recovery.
- Mismatch between synthetic noise assumptions and true detector response.

These modes are tracked in LP4 artifacts and should be revisited before LP5 performance tuning.

