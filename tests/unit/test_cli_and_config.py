from __future__ import annotations

import json
from pathlib import Path

import pytest

from trackml_reco.app.cli import build_parser
from trackml_reco.config import (
    LATEST_CONFIG_VERSION,
    export_canonical_payload,
    load_runtime_config,
    normalize_config_payload,
)
from trackml_reco.config.registry import BRANCHER_KEYS


def test_cli_parser_reads_optimization_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--brancher",
            "sa",
            "--optimize",
            "--opt-iterations",
            "12",
            "--opt-n-init",
            "4",
        ]
    )
    assert args.brancher == "sa"
    assert args.optimize is True
    assert args.opt_iterations == 12
    assert args.opt_n_init == 4


def test_load_runtime_config_supports_legacy_payload() -> None:
    cfg = load_runtime_config(Path("config.json"))
    assert set(cfg.branchers.keys()) == set(BRANCHER_KEYS)


def test_load_runtime_config_supports_canonical_branchers_payload(tmp_path: Path) -> None:
    legacy_payload = json.loads(Path("config.json").read_text())
    normalized = normalize_config_payload(legacy_payload)
    canonical = {"branchers": normalized}

    config_path = tmp_path / "canonical_config.json"
    config_path.write_text(json.dumps(canonical), encoding="utf-8")

    cfg = load_runtime_config(config_path)
    assert set(cfg.branchers.keys()) == set(BRANCHER_KEYS)
    assert cfg.runtime_params("ekf")["B_z"] == normalized["ekf"]["B_z"]


def test_load_runtime_config_supports_explicit_versioned_canonical_payload(tmp_path: Path) -> None:
    legacy_payload = json.loads(Path("config.json").read_text())
    normalized = normalize_config_payload(legacy_payload)
    canonical = {"config_version": 2, "branchers": normalized}

    config_path = tmp_path / "canonical_v2_config.json"
    config_path.write_text(json.dumps(canonical), encoding="utf-8")

    cfg = load_runtime_config(config_path)
    assert set(cfg.branchers.keys()) == set(BRANCHER_KEYS)


def test_load_runtime_config_raises_on_missing_branchers(tmp_path: Path) -> None:
    bad_payload = {
        "branchers": {
            "ekf": {
                "noise_std": 0.1,
                "B_z": 0.002,
                "layer_surfaces": None,
            }
        }
    }
    config_path = tmp_path / "bad_config.json"
    config_path.write_text(json.dumps(bad_payload), encoding="utf-8")

    with pytest.raises(KeyError):
        load_runtime_config(config_path)


def test_normalize_config_payload_rejects_unsupported_version() -> None:
    with pytest.raises(ValueError):
        normalize_config_payload({"config_version": 999, "branchers": {}})


def test_export_canonical_payload_uses_latest_version() -> None:
    cfg = load_runtime_config(Path("config.json"))
    payload = export_canonical_payload(cfg)

    assert payload["config_version"] == LATEST_CONFIG_VERSION
    assert set(payload["branchers"].keys()) == set(BRANCHER_KEYS)
