from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class BrancherFixture:
    trees: Dict[Tuple[int, int], Tuple[cKDTree, np.ndarray, np.ndarray]]
    layer_surfaces: Dict[Tuple[int, int], dict]
    layers: List[Tuple[int, int]]
    seed_xyz: np.ndarray
    t: np.ndarray


def make_brancher_fixture(
    n_layers: int = 4,
    cands_per_layer: int = 6,
    seed: int = 7,
) -> BrancherFixture:
    """Create a deterministic synthetic geometry used across LP3 tests."""
    rng = np.random.default_rng(seed)

    seed_xyz = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.08, 0.01, 0.10],
            [0.16, 0.02, 0.20],
        ],
        dtype=np.float64,
    )
    t = np.array([0.0, 1.0, 2.0], dtype=np.float64)

    trees: Dict[Tuple[int, int], Tuple[cKDTree, np.ndarray, np.ndarray]] = {}
    layer_surfaces: Dict[Tuple[int, int], dict] = {}
    layers: List[Tuple[int, int]] = []

    next_hit_id = 1
    for i in range(n_layers):
        layer = (8, i + 4)
        layers.append(layer)

        target = np.array(
            [0.16 + 0.08 * (i + 1), 0.02 + 0.01 * (i + 1), 0.30 + 0.10 * i], dtype=np.float64
        )

        noise = rng.normal(loc=0.0, scale=0.010, size=(cands_per_layer, 3))
        pts = np.ascontiguousarray(target[None, :] + noise)
        pts[0] = target

        ids = np.arange(next_hit_id, next_hit_id + cands_per_layer, dtype=np.int64)
        next_hit_id += cands_per_layer

        trees[layer] = (cKDTree(pts), pts, ids)
        layer_surfaces[layer] = {
            "type": "disk",
            "n": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "p": np.array([0.0, 0.0, float(target[2])], dtype=np.float64),
        }

    return BrancherFixture(
        trees=trees,
        layer_surfaces=layer_surfaces,
        layers=layers,
        seed_xyz=seed_xyz,
        t=t,
    )


def make_trackml_truth_submission_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic toy truth/submission pair for regression checks."""
    truth = pd.DataFrame(
        {
            "hit_id": [1, 2, 3, 4],
            "particle_id": [10, 10, 20, 20],
            "weight": [0.25, 0.25, 0.25, 0.25],
        }
    )
    submission = pd.DataFrame(
        {
            "hit_id": [1, 2, 3, 4],
            "track_id": [100, 100, 200, 300],
        }
    )
    return truth, submission
