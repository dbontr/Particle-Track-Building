# Contributing Guide

Thanks for contributing to `Particle-Track-Building`.

## Prerequisites

- Python 3.9+
- `git`
- A virtual environment (`python3 -m venv .venv`)

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install docs tooling if you plan to edit docs:

```bash
python -m pip install -e ".[docs]"
```

## Common Commands

```bash
make format        # apply Black
make format-check  # verify formatting
make lint          # ruff checks
make typecheck     # mypy checks
make test          # pytest + coverage
make check         # lint + typecheck + tests
make validate      # LP4 validation suite
make bench-check   # LP5 quick benchmark with strict thresholds
python -m mkdocs build --strict  # docs + API reference build
```

## Pull Request Expectations

- Keep changes scoped and explain the motivation.
- Add or update tests when behavior changes.
- Keep docs in sync for public API, config schema, or operational workflow updates.
- Complete the PR validation checklist in `.github/pull_request_template.md`.

## Config Schema Changes

When changing runtime configuration:

- Add migration notes in `docs/config-migrations.md`.
- Preserve compatibility where possible.
- Add tests under `tests/unit/test_cli_and_config.py` for new schema behavior.

## Reproducibility

Before requesting review for correctness or performance-sensitive changes, run:

```bash
make validate
make bench-check
```

Use `docs/reproducibility.md` for full environment capture and artifact expectations.

## Code of Conduct

This project follows the Contributor Covenant. See `CODE_OF_CONDUCT.md`.
