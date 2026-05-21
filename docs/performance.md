# Performance and Scalability (LP5)

This document describes the LP5 benchmark/profiling workflow and summarizes the before/after performance results from the LP5 optimization pass.

## Reproducible benchmark harness

LP5 adds a deterministic benchmark harness under `bench/`:

- `bench/run.py`: end-to-end benchmark runner
- `bench/fixtures.py`: fixed synthetic datasets/seeded fixtures
- `bench/budgets.json`: strict performance thresholds (budget gates)
- `bench/baseline.json`: pre-LP5 baseline numbers used for before/after delta

Run commands:

```bash
python -m bench.run --quick
python -m bench.run --quick --strict
python -m bench.run --strict
```

Artifacts are written to `bench/artifacts/`:

- `benchmark_results.csv`
- `benchmark_micro.csv`
- `benchmark_branchers.csv`
- `benchmark_results.json`
- `benchmark_summary.md`

## Profiling scripts (CPU/time/memory)

LP5 hotspot profiling entrypoint:

```bash
python -m bench.profile_hotspots --scenario all --repeats 300
```

Supported scenarios:

- `gating`
- `seeds`
- `metrics`
- `brancher_ekf`
- `all`

Profiling artifacts (written to `bench/artifacts/`):

- `profile_<scenario>.txt` (cProfile cumulative-time report)
- `profile_summary.json` (elapsed + current/peak tracemalloc MB)

## LP5 optimization scope

Implemented LP5 changes include:

- Candidate gating/top-k hot path optimization (`trackml_reco/branchers/gating.py`).
- Reduced seed-building DataFrame churn (`trackml_reco/track_builder.py`).
- Reduced per-track truth filtering overhead in optimization objective (`trackml_reco/optimization/core.py`).
- Numba warmup/precompile helpers (`trackml_reco/ekf_kernels.py`).
- Parallel hit-claim contention instrumentation + lower-contention precheck (`trackml_reco/parallel_track_builder.py`).
- Strict algorithm-specific budget checks via benchmark thresholds (`bench/budgets.json`, `bench/run.py`).

## Before/after benchmark table

Baseline (`before`) values come from `bench/baseline.json` (captured pre-LP5).
`After` values come from `bench/artifacts/benchmark_results.json` generated on April 21, 2026.

### Microbenchmarks

| Metric | Before (ms) | After (ms) | Delta |
| --- | ---: | ---: | ---: |
| gating_topk_ms | 0.140 | 0.088 | -36.9% |
| seed_build_ms | 105.441 | 48.256 | -54.2% |
| metrics_ms | 0.449 | 0.461 | +2.8% |

### Branchers (per run)

| Brancher | Before (ms) | After (ms) | Delta |
| --- | ---: | ---: | ---: |
| ekf | 5.433 | 5.455 | +0.4% |
| astar | 3.528 | 2.608 | -26.1% |
| aco | 14.726 | 15.167 | +3.0% |
| pso | 28.500 | 26.725 | -6.2% |
| sa | 6.057 | 6.165 | +1.8% |
| ga | 37.181 | 32.800 | -11.8% |
| hungarian | 1.159 | 1.216 | +4.9% |

### Parallel contention + warmup

- Contention elapsed: `1.950 ms` (budget `10.0 ms`)
- Avg lock wait: `0.133 us`
- Avg lock hold: `0.481 us`
- Claim success rate: `0.361`
- Numba warmup speedup (cold/warm): `1.07x` (cache/noise sensitive; inspect cold/warm fields in artifact JSON)

## Budget gating and CI/nightly integration

LP5 threshold checks are executable via:

```bash
make bench-check
```

The benchmark suite is also covered by integration tests (`tests/integration/test_lp5_benchmarks.py`) in quick mode, including strict-threshold execution.
