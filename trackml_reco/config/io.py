from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping

from trackml_reco.config.models import BaseBrancherConfig, RuntimeConfig
from trackml_reco.config.registry import (
    BRANCHER_BY_LEGACY_KEY,
    BRANCHER_KEYS,
    LEGACY_KEY_BY_BRANCHER,
    MODEL_BY_BRANCHER,
)

try:
    import orjson as _orjson
except Exception:  # pragma: no cover
    _orjson = None

LATEST_CONFIG_VERSION = 2
SUPPORTED_CONFIG_VERSIONS = (1, 2)


def _loads_json(path: Path) -> MutableMapping[str, Any]:
    if _orjson is not None:
        return _orjson.loads(path.read_bytes())
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_config_version(payload: Mapping[str, Any]) -> int:
    raw = payload.get("config_version")
    if raw is None:
        if "branchers" in payload and isinstance(payload["branchers"], Mapping):
            return 2
        return 1
    if not isinstance(raw, int):
        raise ValueError("config_version must be an integer when provided")
    if raw not in SUPPORTED_CONFIG_VERSIONS:
        raise ValueError(
            f"Unsupported config_version={raw}. Supported versions: {SUPPORTED_CONFIG_VERSIONS}"
        )
    return raw


def normalize_config_payload(payload: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Normalize legacy and canonical payloads to canonical brancher-keyed shape."""
    version = _resolve_config_version(payload)
    if version == 2:
        if "branchers" not in payload or not isinstance(payload["branchers"], Mapping):
            raise ValueError(
                "config_version=2 requires a top-level 'branchers' mapping keyed by brancher id."
            )
        branchers = payload["branchers"]
        return {
            k: dict(v)
            for k, v in branchers.items()
            if k in BRANCHER_KEYS and isinstance(v, Mapping)
        }

    out: Dict[str, Dict[str, Any]] = {}
    for key, value in payload.items():
        if key == "config_version":
            continue
        if key in BRANCHER_BY_LEGACY_KEY and isinstance(value, Mapping):
            out[BRANCHER_BY_LEGACY_KEY[key]] = dict(value)
        elif key in BRANCHER_KEYS and isinstance(value, Mapping):
            out[key] = dict(value)
    return out


def load_runtime_config(path: Path) -> RuntimeConfig:
    raw = _loads_json(path)
    normalized = normalize_config_payload(raw)
    missing = [k for k in BRANCHER_KEYS if k not in normalized]
    if missing:
        raise KeyError(f"Missing brancher configs: {missing}")

    typed: Dict[str, BaseBrancherConfig] = {}
    for key in BRANCHER_KEYS:
        model = MODEL_BY_BRANCHER[key]
        typed[key] = model.from_mapping(normalized[key])
    return RuntimeConfig(branchers=typed)


def runtime_brancher_params(config: RuntimeConfig, key: str) -> Dict[str, Any]:
    if key not in BRANCHER_KEYS:
        raise KeyError(f"Unsupported brancher key '{key}'. Expected one of {BRANCHER_KEYS}")
    return config.runtime_params(key)


def inject_layer_surfaces(config: RuntimeConfig, layer_surfaces: dict) -> RuntimeConfig:
    for key in BRANCHER_KEYS:
        cfg = config.get_brancher(key)
        cfg.layer_surfaces = layer_surfaces
    return config


def export_legacy_payload(config: RuntimeConfig) -> Dict[str, Dict[str, Any]]:
    payload: Dict[str, Dict[str, Any]] = {}
    for key in BRANCHER_KEYS:
        payload[LEGACY_KEY_BY_BRANCHER[key]] = config.runtime_params(key)
    return payload


def export_canonical_payload(
    config: RuntimeConfig,
    *,
    config_version: int = LATEST_CONFIG_VERSION,
) -> Dict[str, Any]:
    if config_version != LATEST_CONFIG_VERSION:
        raise ValueError(
            f"Only config_version={LATEST_CONFIG_VERSION} can be emitted as canonical payload."
        )
    return {
        "config_version": config_version,
        "branchers": {key: config.runtime_params(key) for key in BRANCHER_KEYS},
    }
