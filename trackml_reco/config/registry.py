from __future__ import annotations

from typing import Dict, Type

from trackml_reco.config.models import (
    ACOConfig,
    AStarConfig,
    BaseBrancherConfig,
    EKFConfig,
    GAConfig,
    HungarianConfig,
    PSOConfig,
    SAConfig,
)

BRANCHER_KEYS: tuple[str, ...] = ("ekf", "astar", "aco", "pso", "sa", "ga", "hungarian")

LEGACY_KEY_BY_BRANCHER: Dict[str, str] = {
    "ekf": "ekf_config",
    "astar": "ekfastar_config",
    "aco": "ekfaco_config",
    "pso": "ekfpso_config",
    "sa": "ekfsa_config",
    "ga": "ekfga_config",
    "hungarian": "ekfhungarian_config",
}

BRANCHER_BY_LEGACY_KEY: Dict[str, str] = {v: k for k, v in LEGACY_KEY_BY_BRANCHER.items()}

MODEL_BY_BRANCHER: Dict[str, Type[BaseBrancherConfig]] = {
    "ekf": EKFConfig,
    "astar": AStarConfig,
    "aco": ACOConfig,
    "pso": PSOConfig,
    "sa": SAConfig,
    "ga": GAConfig,
    "hungarian": HungarianConfig,
}
