# Reproducibility Guide

This document captures the exact commands to reproduce quality and performance signals.

## Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip install -e ".[docs]"
```

## Deterministic Validation (LP4)

Run strict validation suite:

```bash
make validate
```

Quick validation smoke:

```bash
python -m validation.run --quick
```

Expected artifacts under `validation/artifacts/`:

- `scorecard.csv`
- `sensitivity.csv`
- `stability.csv`
- `calibration.csv`
- `kernel_consistency.csv`
- `summary.md`

## Deterministic Benchmarking (LP5)

Quick benchmark (non-strict):

```bash
python -m bench.run --quick
```

Quick benchmark with threshold gate:

```bash
make bench-check
```

Full benchmark with strict budgets:

```bash
python -m bench.run --strict
```

Expected artifacts under `bench/artifacts/`:

- `benchmark_results.csv`
- `benchmark_micro.csv`
- `benchmark_branchers.csv`
- `benchmark_results.json`
- `benchmark_summary.md`

## Packaging Reproducibility

```bash
python -m pip install build==1.2.2.post1 twine==6.1.0
python -m build
python -m twine check dist/*
```

## Documentation Reproducibility

```bash
python -m mkdocs build --strict
```

## Suggested Provenance Capture

For release notes and experiment logs, capture:

```bash
git rev-parse HEAD
python --version
python -m pip freeze
```
