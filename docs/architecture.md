# Architecture Overview

This project is structured around a brancher-agnostic tracking pipeline with explicit separation between application orchestration, config normalization, brancher execution, and scientific validation.

## Core Layers

1. CLI / app orchestration (`trackml_reco.app.*`)
2. Typed config normalization (`trackml_reco.config.*`)
3. Tracking execution (`trackml_reco.track_builder`, `trackml_reco.parallel_track_builder`)
4. Brancher implementations (`trackml_reco.branchers.*`)
5. Evaluation and optimization (`trackml_reco.metrics`, `trackml_reco.optimization.*`)
6. Scientific quality suites (`validation/`, `bench/`)

## Data Flow

1. Input TrackML event data is loaded and preprocessed.
2. Layer KD-tree indices are built for efficient candidate lookup.
3. Seeds are generated and fed to a selected brancher.
4. Branchers run EKF propagation/update and candidate gating per layer.
5. `TrackBuilder` or `CollaborativeParallelTrackBuilder` chooses best-scoring branches and claims hits.
6. Metrics, validation scorecards, and benchmark artifacts are produced for quality/performance checks.

## Brancher Contract

All branchers extend `Brancher` and implement:

```python
run(seed_xyz, layers, t, plot_tree=False, *, deny_hits=None) -> (branches, graph)
```

Each branch returns trajectory points, hit ids, EKF state/covariance, and scalar score.

## Parallel Model

`CollaborativeParallelTrackBuilder` uses a shared hit-book to arbitrate hit ownership across workers. Claims are score-gated, conflict-aware, and budget-constrained to maintain deterministic behavior under contention.

## Compatibility Policy

- `trackml_reco.main` and `trackml_reco.optimize` are compatibility facades.
- Public stable imports are listed in [api-surface.md](api-surface.md).
- Schema migration guidance is versioned in [config-migrations.md](config-migrations.md).
