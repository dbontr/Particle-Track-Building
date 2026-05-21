from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from trackml_reco.hit_pool import HitPool


@dataclass(frozen=True)
class BrancherBenchFixture:
    trees: Dict[Tuple[int, int], Tuple[cKDTree, np.ndarray, np.ndarray]]
    layer_surfaces: Dict[Tuple[int, int], dict]
    layers: List[Tuple[int, int]]
    seed_xyz: np.ndarray
    t: np.ndarray


@dataclass(frozen=True)
class HitPoolBenchFixture:
    hit_pool: HitPool
    layer_surfaces: Dict[Tuple[int, int], dict]


def make_brancher_fixture(
    n_layers: int = 6,
    cands_per_layer: int = 12,
    seed: int = 19,
) -> BrancherBenchFixture:
    """Create a deterministic synthetic geometry for brancher benchmarks."""
    rng = np.random.default_rng(int(seed))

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
    for i in range(int(n_layers)):
        layer = (8, i + 4)
        layers.append(layer)

        target = np.array(
            [0.16 + 0.08 * (i + 1), 0.02 + 0.01 * (i + 1), 0.30 + 0.10 * i],
            dtype=np.float64,
        )

        pts = np.empty((int(cands_per_layer), 3), dtype=np.float64)
        pts[0] = target

        n_close = max(1, (int(cands_per_layer) - 1) // 2)
        n_far = int(cands_per_layer) - 1 - n_close
        if n_close > 0:
            pts[1 : 1 + n_close] = target + rng.normal(scale=0.010, size=(n_close, 3))
        if n_far > 0:
            pts[1 + n_close :] = target + rng.normal(scale=0.050, size=(n_far, 3))

        ids = np.arange(next_hit_id, next_hit_id + int(cands_per_layer), dtype=np.int64)
        next_hit_id += int(cands_per_layer)

        trees[layer] = (cKDTree(pts), np.ascontiguousarray(pts), ids)
        layer_surfaces[layer] = {
            "type": "disk",
            "n": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "p": np.array([0.0, 0.0, float(target[2])], dtype=np.float64),
        }

    return BrancherBenchFixture(
        trees=trees,
        layer_surfaces=layer_surfaces,
        layers=layers,
        seed_xyz=seed_xyz,
        t=t,
    )


def make_hit_pool_fixture(
    n_particles: int = 220,
    n_layers: int = 8,
    duplicates_per_layer: int = 2,
    seed: int = 123,
) -> HitPoolBenchFixture:
    """Create deterministic hit/pt-cut DataFrames for TrackBuilder benchmarks."""
    rng = np.random.default_rng(int(seed))

    rows = []
    hit_id = 1
    for pid in range(1, int(n_particles) + 1):
        phi0 = 0.004 * float(pid)
        for layer_idx in range(int(n_layers)):
            vol = 8
            lay = 4 + layer_idx
            r0 = 0.18 + 0.05 * layer_idx
            z0 = 0.12 * layer_idx + 0.001 * float(pid)

            for dup in range(int(duplicates_per_layer)):
                r = r0 + 0.0025 * dup + float(rng.normal(0.0, 1e-4))
                phi = phi0 + 0.0004 * dup + float(rng.normal(0.0, 2e-4))
                x = r * float(np.cos(phi))
                y = r * float(np.sin(phi))
                z = z0 + float(rng.normal(0.0, 1e-4))
                rows.append(
                    {
                        "hit_id": hit_id,
                        "particle_id": pid,
                        "volume_id": vol,
                        "layer_id": lay,
                        "x": x,
                        "y": y,
                        "z": z,
                        "weight": 1.0,
                    }
                )
                hit_id += 1

    hits = pd.DataFrame(rows)
    pt_cut_hits = hits.copy()

    layer_surfaces: Dict[Tuple[int, int], dict] = {}
    vol_arr = np.asarray(hits["volume_id"].to_numpy(dtype=np.int64, copy=False), dtype=np.int64)
    lay_arr = np.asarray(hits["layer_id"].to_numpy(dtype=np.int64, copy=False), dtype=np.int64)
    z_arr = np.asarray(hits["z"].to_numpy(dtype=np.float64, copy=False), dtype=np.float64)
    layers = sorted({(int(v), int(l)) for v, l in np.column_stack((vol_arr, lay_arr))})
    for layer in layers:
        mask = (vol_arr == layer[0]) & (lay_arr == layer[1])
        z_mean = float(np.mean(z_arr[mask])) if np.any(mask) else 0.0
        layer_surfaces[layer] = {
            "type": "disk",
            "n": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "p": np.array([0.0, 0.0, z_mean], dtype=np.float64),
        }

    return HitPoolBenchFixture(hit_pool=HitPool(hits, pt_cut_hits), layer_surfaces=layer_surfaces)
