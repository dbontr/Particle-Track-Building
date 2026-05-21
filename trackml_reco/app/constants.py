from __future__ import annotations

from trackml_reco.branchers.aco import HelixEKFACOBrancher
from trackml_reco.branchers.astar import HelixEKFAStarBrancher
from trackml_reco.branchers.ekf import HelixEKFBrancher
from trackml_reco.branchers.ga import HelixEKFGABrancher
from trackml_reco.branchers.hungarian import HelixEKFHungarianBrancher
from trackml_reco.branchers.pso import HelixEKFPSOBrancher
from trackml_reco.branchers.sa import HelixEKFSABrancher
from trackml_reco.config.registry import BRANCHER_KEYS

BRANCHER_MAP = {
    "ekf": HelixEKFBrancher,
    "astar": HelixEKFAStarBrancher,
    "aco": HelixEKFACOBrancher,
    "pso": HelixEKFPSOBrancher,
    "sa": HelixEKFSABrancher,
    "ga": HelixEKFGABrancher,
    "hungarian": HelixEKFHungarianBrancher,
}

__all__ = ["BRANCHER_KEYS", "BRANCHER_MAP"]
