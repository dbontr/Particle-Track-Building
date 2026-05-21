#!/usr/bin/env python3
"""Deprecated compatibility entry point for the LP2 app refactor.

Canonical runtime orchestration now lives under ``trackml_reco.app``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Tuple

import numpy as np
import pandas as pd

from trackml_reco.app.events import resolve_event_paths
from trackml_reco.app.logging_utils import apply_plotting_guard, setup_logging
from trackml_reco.app.runner import compute_layer_surfaces
from trackml_reco.app.runner import main as _app_main
from trackml_reco.app.runner import run
from trackml_reco.app.cli import build_parser
from trackml_reco.config import (
    export_legacy_payload,
    load_runtime_config,
    runtime_brancher_params,
)
from trackml_reco.config.registry import BRANCHER_BY_LEGACY_KEY, LEGACY_KEY_BY_BRANCHER


def _warn_deprecated(symbol: str) -> None:
    warnings.warn(
        f"trackml_reco.main.{symbol} is deprecated; use trackml_reco.app.{symbol} instead.",
        DeprecationWarning,
        stacklevel=2,
    )


def load_config(config_path: Path) -> MutableMapping[str, dict]:
    _warn_deprecated("load_config")
    cfg = load_runtime_config(config_path)
    return export_legacy_payload(cfg)


def resolve_brancher_config_key(brancher: str) -> str:
    _warn_deprecated("resolve_brancher_config_key")
    if brancher in LEGACY_KEY_BY_BRANCHER:
        return LEGACY_KEY_BY_BRANCHER[brancher]
    if brancher in BRANCHER_BY_LEGACY_KEY:
        return brancher
    raise KeyError(f"Unknown brancher key: {brancher}")


def inject_layer_surfaces_into_configs(
    config: MutableMapping[str, dict],
    layer_surfaces: Dict[Tuple[int, int], Mapping[str, float | np.ndarray]],
) -> MutableMapping[str, dict]:
    _warn_deprecated("inject_layer_surfaces_into_configs")
    out = dict(config)
    for key in list(LEGACY_KEY_BY_BRANCHER.values()):
        if key in out and isinstance(out[key], dict):
            section = dict(out[key])
            section["layer_surfaces"] = layer_surfaces
            out[key] = section
    return out


def _resolve_event_paths(file_arg: str, n_events: int) -> List[Path]:
    _warn_deprecated("_resolve_event_paths")
    return resolve_event_paths(file_arg, n_events)


def _deep_update(d: dict, u: dict) -> dict:
    out = dict(d)
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def main() -> None:
    _app_main()


__all__ = [
    "build_parser",
    "setup_logging",
    "apply_plotting_guard",
    "compute_layer_surfaces",
    "load_config",
    "inject_layer_surfaces_into_configs",
    "resolve_brancher_config_key",
    "_resolve_event_paths",
    "run",
    "main",
]


if __name__ == "__main__":
    main()
