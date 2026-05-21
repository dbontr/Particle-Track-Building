## Summary

- What changed?
- Why was this change needed?

## Validation

- [ ] `make format-check`
- [ ] `make lint`
- [ ] `make typecheck`
- [ ] `python -m pytest`
- [ ] `make validate` (if correctness-sensitive changes)
- [ ] `make bench-check` (if runtime-sensitive changes)
- [ ] `python -m mkdocs build --strict` (if docs or public API changed)

## Release / Risk Checklist

- [ ] Backward compatibility impact reviewed
- [ ] `CHANGELOG.md` updated when user-visible behavior changed
- [ ] Config schema/version impact reviewed (see `docs/config-migrations.md`)
- [ ] New dependencies reviewed for license/security implications
