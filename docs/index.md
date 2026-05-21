# Particle Track Building Docs

`Particle-Track-Building` provides EKF-based particle track reconstruction with multiple meta-heuristic branchers, plus validation and benchmarking workflows designed for reproducible iteration.

## Documentation Map

- [Architecture](architecture.md): system boundaries, module layout, and data flow.
- [Accuracy Validation](accuracy.md): LP4 validation design and artifact expectations.
- [Performance](performance.md): LP5 benchmark harness and performance budgets.
- [Reproducibility](reproducibility.md): exact environment, validation, and benchmark commands.
- [Config Migrations](config-migrations.md): versioned config schema evolution and migration guidance.
- [API Surface](api-surface.md): stable public imports and compatibility policy.
- [API Reference](api-reference.md): docstring-driven generated API pages.
- [Release Checklist](release-checklist.md): release sign-off criteria and process.

## Quick Start Commands

```bash
make check
make validate
make bench-check
python -m mkdocs build --strict
```

See `README.md` for runtime CLI examples and dataset setup.
