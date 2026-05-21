# Release Checklist

Use this checklist before cutting a release tag (`vX.Y.Z`).

## Technical Gates

- [ ] CI is green on default branch (`lint`, `typecheck`, test matrix, benchmark gate, package check, docs build).
- [ ] Dependency scan workflow passes (`pip-audit`).
- [ ] `make validate` passes on the release commit.
- [ ] `make bench-check` passes on the release commit.
- [ ] `python -m build && python -m twine check dist/*` succeeds locally or in CI.

## Documentation and Compatibility

- [ ] `CHANGELOG.md` is updated with user-visible changes.
- [ ] Public API changes are reflected in docs (`docs/api-surface.md`, `docs/api-reference.md`).
- [ ] Config schema changes are documented in `docs/config-migrations.md`.
- [ ] Reproducibility commands remain current in `docs/reproducibility.md`.

## Tag and Publish

- [ ] Tag release commit: `git tag vX.Y.Z`.
- [ ] Push tag: `git push origin vX.Y.Z`.
- [ ] Confirm GitHub Release workflow published wheel + sdist artifacts.
- [ ] If `PUBLISH_TO_PYPI=true`, confirm package appears on PyPI.

## Sign-Off Criteria

A release is considered signed off only when:

1. All technical and documentation gates above are checked.
2. At least one maintainer verifies artifact installation (`pip install <artifact>`).
3. Release notes summarize behavioral, performance, and compatibility impact.
