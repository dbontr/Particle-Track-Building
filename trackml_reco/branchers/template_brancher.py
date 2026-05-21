"""Reference template for implementing a new brancher.

Copy this class into a new module and adapt scoring/search logic in ``run``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from trackml_reco.branchers.brancher import Brancher


class HelixEKFTemplateBrancher(Brancher):
    """Minimal extension example for adding a new branching strategy."""

    def __init__(
        self,
        trees: Dict[Tuple[int, int], Tuple[cKDTree, np.ndarray, np.ndarray]],
        layer_surfaces: Dict[Tuple[int, int], dict],
        noise_std: float = 0.1,
        B_z: float = 0.002,
        max_cands: int = 10,
        step_candidates: int = 3,
        gate_multiplier: float = 3.0,
        gate_tighten: float = 0.15,
    ) -> None:
        super().__init__(
            trees=trees,
            layers=list(layer_surfaces.keys()),
            noise_std=noise_std,
            B_z=B_z,
            max_cands=max_cands,
            step_candidates=step_candidates,
            gate_multiplier=gate_multiplier,
            gate_tighten=gate_tighten,
        )
        self.layer_surfaces = layer_surfaces

    def run(
        self,
        seed_xyz: np.ndarray,
        layers: List[Tuple[int, int]],
        t: Optional[np.ndarray],
        plot_tree: bool = False,
        *,
        deny_hits: Optional[Sequence[int]] = None,
    ) -> Tuple[List[Dict[str, Any]], nx.DiGraph]:
        if len(seed_xyz) < 3:
            return [], nx.DiGraph()

        dt0 = float((t[1] - t[0]) if (t is not None and len(t) >= 2) else 1.0)
        v0, k0 = self._estimate_seed_helix(seed_xyz, dt0, self.B_z)
        state = np.hstack([seed_xyz[2], v0, k0])
        cov = np.eye(self.state_dim, dtype=self.dtype) * 0.1

        traj = [seed_xyz[0], seed_xyz[1], seed_xyz[2]]
        hit_ids: list[int] = []
        score = 0.0

        for i, layer in enumerate(layers):
            dt = dt0
            if layer in self.layer_surfaces:
                dt = self._solve_dt_to_surface(state, self.layer_surfaces[layer], dt_init=dt0)
            x_pred, P_pred, S, H = self._ekf_predict(state, cov, dt)
            pts, ids, chi2 = self._layer_topk_candidates(
                x_pred,
                S,
                layer,
                k=1,
                depth_frac=(i + 1) / max(1, len(layers)),
                deny_hits=deny_hits,
            )
            if ids.size == 0:
                break
            z = pts[0]
            state, cov = self._ekf_update_meas(x_pred, P_pred, z, H, S)
            traj.append(z)
            hit_ids.append(int(ids[0]))
            score += float(chi2[0])

        branch = {"traj": traj, "hit_ids": hit_ids, "state": state, "cov": cov, "score": score}
        return [branch], nx.DiGraph()
