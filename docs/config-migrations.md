# Config Schema Migrations

Runtime config now supports explicit versioning via top-level `config_version`.

## Supported Versions

| Version | Status | Shape |
| --- | --- | --- |
| 1 | Supported (legacy) | Top-level legacy keys (`ekf_config`, `ekfastar_config`, ...) |
| 2 | Current | Canonical `branchers` map keyed by brancher id (`ekf`, `astar`, ...) |

If `config_version` is omitted, loader behavior is:

- infer version 2 when `branchers` exists;
- otherwise infer version 1.

Unsupported versions fail fast with `ValueError`.

## v1 -> v2 Migration

### Before (v1)

```json
{
  "config_version": 1,
  "ekf_config": { "noise_std": 0.1, "B_z": 0.002 },
  "ekfastar_config": { "noise_std": 0.1, "B_z": 0.002 }
}
```

### After (v2)

```json
{
  "config_version": 2,
  "branchers": {
    "ekf": { "noise_std": 0.1, "B_z": 0.002 },
    "astar": { "noise_std": 0.1, "B_z": 0.002 }
  }
}
```

## In-Code Helpers

- `normalize_config_payload(payload)` accepts v1 and v2 payloads and returns canonical brancher-keyed dict.
- `export_legacy_payload(runtime_config)` emits v1-compatible shape.
- `export_canonical_payload(runtime_config)` emits v2 canonical shape.

## Compatibility Notes

- Existing `config.json` can remain at v1 during transition.
- New integrations should prefer v2 canonical shape.
- Any schema addition/removal should append a new version entry in this document and include tests in `tests/unit/test_cli_and_config.py`.
