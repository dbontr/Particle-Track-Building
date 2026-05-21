# Particle-Track-Building: Large Pass (LP) Cleanup Roadmap

This roadmap is designed to take the repository from "works locally" to "reliable, testable, reproducible, and publishable" in **6 large passes**.

## Current Baseline (Observed)

- No automated tests are present (`pytest` reports "no tests ran").
- Packaging is legacy (`setup.py` only, no `pyproject.toml`).
- Dependency source uses floating GitHub `master` for `trackml` (non-reproducible).
- Core modules are very large (e.g., `optimize.py`, `track_builder.py`, `branchers/brancher.py`, `main.py`).
- Broad `except Exception` use in hot paths and orchestration paths makes failures harder to trust/debug.
- Public API surface is broad/uncurated in `trackml_reco/__init__.py`.

---

## LP1 - Foundation, Packaging, and Repo Standards

### Goals

- Make the project install/build consistently.
- Define code quality standards and baseline tooling.
- Remove ambiguity around supported Python/runtime versions.

### TODOs

- [x] Migrate packaging from `setup.py` to `pyproject.toml` (PEP 517/518 + PEP 621 metadata).
- [x] Keep a thin compatibility `setup.py` only if required, otherwise remove it.
- [x] Pin critical dependencies (especially `trackml`) to immutable versions/commit SHAs.
- [x] Split dependency groups: runtime, dev, speed/profiling, docs.
- [x] Add `README` section for exact local setup + deterministic install path.
- [x] Add `ruff` + `black` + `mypy` configs.
- [x] Add pre-commit hooks for formatting/lint/type checks.
- [x] Add `.editorconfig` and standardize line endings/indentation.
- [x] Add project-wide logging policy (`INFO` default, structured debug fields).
- [x] Define semantic versioning + changelog format (`CHANGELOG.md`).

### Exit Criteria

- `pip install -e .[dev]` works on a clean environment.
- Lint/type/format commands are codified and runnable from one command (`make check` or equivalent).
- Reproducible installation documented and verified end-to-end.

---

## LP2 - Architecture Refactor and API Surface Cleanup

### Goals

- Break monolith files into coherent modules.
- Establish clear public API boundaries.
- Reduce coupling between CLI/orchestration/core math.

### TODOs

- [x] Split `main.py` into CLI parsing, config loading, run orchestration, and reporting modules.
- [x] Split `optimize.py` into optimizer core, parameter space schema, progress/reporting, and plotting.
- [x] Split `branchers/brancher.py` into base abstractions, EKF math, gating/candidate services, geometry helpers.
- [x] Introduce typed config models (dataclasses or pydantic) for each brancher config section.
- [x] Replace free-form dict plumbing with typed objects at module boundaries.
- [x] Reduce wildcard-style public exports in `trackml_reco/__init__.py` to a minimal stable API.
- [x] Move plotting to optional extras path and ensure headless-safe operation by design.
- [x] Add clear extension interface for new branchers (base protocol + docs + example stub).
- [x] Normalize naming conventions for brancher config keys (`ekf_config`, `ekfastar_config`, etc.).
- [x] Add deprecation wrappers for old entry points if any interfaces change.

### Exit Criteria

- No single module should mix CLI + IO + numerical kernel logic.
- API docs identify what is stable vs internal.
- New brancher implementation can be added without editing core orchestration logic.

---

## LP3 - Test System Build-Out (Unit + Integration + Regression)

### Goals

- Introduce full automated test coverage for correctness and regressions.
- Make behavior deterministic with controlled random seeds.
- Validate all branchers under shared contracts.

### TODOs

- [x] Create test layout: `tests/unit`, `tests/integration`, `tests/regression`, `tests/fixtures`.
- [x] Add `pytest.ini` + coverage config and test markers (`slow`, `integration`, `benchmark`).
- [x] Add synthetic deterministic fixture generator for small events.
- [x] Add contract tests for `Brancher` base behavior (shapes, monotonic properties, deny-list semantics).
- [x] Add numeric kernel tests (`ekf_kernels.py`) including fallback paths.
- [x] Add parser/config loading tests for CLI and JSON validation.
- [x] Add tests for each brancher (`ekf`, `astar`, `aco`, `pso`, `sa`, `ga`, `hungarian`) on same fixture.
- [x] Add deterministic seed tests: same seed => same output.
- [x] Add regression snapshots for key metrics (score, recall, precision, mse bands).
- [x] Add smoke test for `trackml-reco` console command.

### Exit Criteria

- CI executes tests automatically.
- Deterministic tests pass with fixed seed.
- Coverage thresholds enforced (example target: 80%+ core logic, 90%+ kernels/utilities).

---

## LP4 - Accuracy and Scientific Validation Hardening

### Goals

- Prove the algorithm is accurate and not numerically fragile.
- Validate claims against controlled baselines and documented metrics.
- Establish confidence in physical/model assumptions.

### TODOs

- [x] Create a `validation/` suite with fixed benchmark events and expected ranges.
- [x] Add baseline comparators: random assignment, simple nearest-neighbor, current EKF baseline.
- [x] Add sensitivity sweeps over noise, gate thresholds, and layer sparsity.
- [x] Add numerical stability checks for singular/near-singular covariance scenarios.
- [x] Replace broad `except Exception` in critical paths with explicit exception classes and fallback policies.
- [x] Add uncertainty calibration checks (gate acceptance vs chi-square expectations).
- [x] Add consistency tests between NumPy and Numba paths.
- [x] Add reproducible scorecards for each brancher and publish summary tables.
- [x] Add validation reports as artifacts (CSV + Markdown summary).
- [x] Document model assumptions and known failure modes in a dedicated `docs/accuracy.md`.

### Exit Criteria

- Each brancher has documented accuracy envelope and runtime profile on benchmark fixtures.
- Validation can be rerun with one command and produce comparable reports.
- Critical-path exceptions are explicit and test-covered.

---

## LP5 - Performance and Scalability Optimization

### Goals

- Improve throughput and memory behavior while preserving correctness.
- Produce evidence-backed optimization, not ad-hoc tuning.
- Make parallel mode predictable and measurable.

### TODOs

- [x] Add reproducible benchmark harness (`bench/`) with fixed datasets and seed.
- [x] Add profiling scripts for CPU/time/memory hotspots.
- [x] Benchmark and optimize candidate gating and top-k selection paths.
- [x] Reduce allocation churn in branch expansion loops (prealloc/reuse where safe).
- [x] Optimize DataFrame-heavy paths in seed building and metrics evaluation.
- [x] Audit Numba JIT warmup and fallback overhead; cache or precompile where useful.
- [x] Measure and improve parallel builder lock contention / hit-claim contention.
- [x] Add algorithm-specific performance budgets (max time per seed/branch).
- [x] Add benchmark thresholds in CI for non-regression (or nightly if too heavy).
- [x] Publish before/after benchmark table in `docs/performance.md`.

### Exit Criteria

- Benchmarks show measurable improvements versus LP1 baseline.
- Performance budgets are enforced and tracked.
- No accepted optimization regresses validated accuracy beyond agreed tolerance.

---

## LP6 - CI/CD, Release Quality, and "Official" Project Finish

### Goals

- Make the repo feel official: governed, automated, and release-ready.
- Ensure every change is validated automatically before merge.
- Deliver contributor and user confidence.

### TODOs

- [x] Add GitHub Actions: lint, typecheck, test matrix, build/package verification.
- [x] Add release pipeline for tags (build wheels/sdist, publish artifacts).
- [x] Add issue templates (bug, perf regression, feature request).
- [x] Add PR template with required validation checklist.
- [x] Add `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and architecture overview docs.
- [x] Add API reference generation (mkdocs/sphinx + docstring pipeline).
- [x] Add reproducibility section with exact benchmark/validation commands.
- [x] Add versioned config migration notes for `config.json` schema changes.
- [x] Add security/dependency scanning (`pip-audit`/`safety`/Dependabot).
- [x] Add final release checklist and sign-off criteria.

### Exit Criteria

- Every PR is gated by CI checks.
- A tagged release can be produced reproducibly.
- New contributors can set up, run tests, and validate results from docs alone.

---

## Execution Order and Timeboxing

- LP1 -> LP2 -> LP3 -> LP4 -> LP5 -> LP6 (strict order; each pass unlocks the next).
- Recommended cadence: **1-2 weeks per LP**.
- Hard rule: do not start next LP until current LP exit criteria are met.

## Fast Start (First 72 Hours)

- [ ] Create branch `codex/lp1-foundation`.
- [ ] Add `pyproject.toml` + tooling configs.
- [ ] Add initial `pytest` structure with first smoke tests.
- [ ] Add CI stub running lint + tests.
- [ ] Freeze/pin dependency strategy for `trackml`.
