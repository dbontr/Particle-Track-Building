from typing import Optional, Sequence, Tuple

import numpy as np


def _safe_max_1d(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    m = float(arr[0])
    for i in range(1, arr.size):
        v = float(arr[i])
        if v > m:
            m = v
    return m


def _mask_not_denied(
    ids: np.ndarray,
    deny_hits: Optional[Sequence[int]],
) -> Optional[np.ndarray]:
    """Return keep-mask for ids not present in ``deny_hits``."""
    if deny_hits is None:
        return None
    n = int(ids.size)
    if n == 0:
        return np.empty(0, dtype=bool)

    # Fast path: set/frozenset membership for small vectors.
    if isinstance(deny_hits, (set, frozenset)):
        if not deny_hits:
            return None
        if n <= 16:
            return np.fromiter((int(h) not in deny_hits for h in ids), dtype=bool, count=n)
        deny_arr = np.fromiter((int(h) for h in deny_hits), dtype=np.int64, count=len(deny_hits))
        return ~np.isin(ids, deny_arr, assume_unique=False)

    # Generic sequence path.
    if len(deny_hits) == 0:
        return None
    if n <= 16 or len(deny_hits) <= 16:
        deny_set = set(int(h) for h in deny_hits)
        return np.fromiter((int(h) not in deny_set for h in ids), dtype=bool, count=n)
    deny_arr = np.fromiter((int(h) for h in deny_hits), dtype=np.int64, count=len(deny_hits))
    return ~np.isin(ids, deny_arr, assume_unique=False)


class CandidateGatingMixin:
    """KD-tree candidate lookup, gating, and deny-list handling."""

    def _gate_radius_trace(
        self,
        S: np.ndarray,
        depth_frac: float = 0.0,
        base_mul: Optional[float] = None,
        tighten: Optional[float] = None,
    ) -> float:
        if base_mul is None:
            base_mul = self.gate_multiplier
        if tighten is None:
            tighten = self.gate_tighten
        lam_max = _safe_max_1d(np.linalg.eigvalsh(S))
        base = float(base_mul * np.sqrt(max(1e-12, lam_max)))
        return base * max(0.5, 1.0 - float(tighten) * float(depth_frac))

    def _get_candidates_in_gate(
        self, pred_pos: np.ndarray, layer: Tuple[int, int], radius: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        pred_pos = np.asarray(pred_pos, dtype=self.dtype)
        tree, points, ids = self.trees[layer]

        idxs = tree.query_ball_point(pred_pos, r=float(radius))
        if idxs:
            idxs_arr = np.asarray(idxs, dtype=np.int64)
            if idxs_arr.size > self.ball_k_fallback:
                k = min(max(self.step_candidates * 4, self.max_cands), len(points))
                dists, knn_idx = tree.query(pred_pos, k=k)
                knn_idx = np.atleast_1d(knn_idx)
                if np.ndim(dists) == 0:
                    dists = np.array([dists], dtype=self.dtype)
                mask = np.asarray(dists <= radius, dtype=bool)
                sel = knn_idx[mask]
                return points[sel], ids[sel]
            pts = points[idxs_arr]
            d2 = np.einsum("ij,ij->i", pts - pred_pos, pts - pred_pos)
            keep = int(min(self.step_candidates, d2.size))
            if keep <= 0:
                return points[:0], ids[:0]
            if keep == d2.size:
                order = np.argsort(d2)
            elif keep == 1:
                order = np.array([int(np.argmin(d2))], dtype=np.int64)
            else:
                order = np.argpartition(d2, keep - 1)[:keep]
                order = order[np.argsort(d2[order])]
            sel = idxs_arr[order]
            return points[sel], ids[sel]

        k = min(max(self.step_candidates * 2, self.max_cands), len(points))
        dists, knn_idx = tree.query(pred_pos, k=k)
        knn_idx = np.atleast_1d(knn_idx)
        if np.ndim(dists) == 0:
            dists = np.array([dists], dtype=self.dtype)
        order = np.argsort(dists)[: self.step_candidates]
        sel = knn_idx[order]
        return points[sel], ids[sel]

    def _layer_topk_candidates(
        self,
        x_pred: np.ndarray,
        S: np.ndarray,
        layer: Tuple[int, int],
        k: int,
        depth_frac: float = 0.0,
        gate_mul: Optional[float] = None,
        gate_tighten: Optional[float] = None,
        deny_hits: Optional[Sequence[int]] = None,
        apply_global_deny: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = self._gate_radius_trace(S, depth_frac, gate_mul, gate_tighten)
        x3 = np.asarray(x_pred[:3], dtype=self.dtype)
        pts, ids = self._get_candidates_in_gate(x3, layer, r)
        if ids.size == 0:
            return pts, ids, np.empty(0, dtype=self.dtype)

        mask = _mask_not_denied(ids, deny_hits)
        if mask is not None:
            pts, ids = pts[mask], ids[mask]
            if ids.size == 0:
                return pts, ids, np.empty(0, dtype=self.dtype)

        diff = pts - x3
        chi2 = self._backend.chi2_batch(diff, S).astype(self.dtype, copy=False)

        if apply_global_deny and self._deny:
            pts, ids, chi2 = self._apply_deny(pts, ids, chi2)

        keep = int(min(k, len(chi2)))
        if keep <= 0:
            return pts[:0], ids[:0], chi2[:0]
        if keep == len(chi2):
            idx = np.argsort(chi2)
        elif keep == 1:
            idx = np.array([int(np.argmin(chi2))], dtype=np.int64)
        else:
            idx = np.argpartition(chi2, keep - 1)[:keep]
            idx = idx[np.argsort(chi2[idx])]
        return pts[idx], ids[idx], chi2[idx]

    @staticmethod
    def gate_radius_trace(S: np.ndarray, mul: float) -> float:
        return float(mul * np.sqrt(max(1e-12, np.trace(S) / 3.0)))

    @staticmethod
    def gate_radius_maxeig(S: np.ndarray, mul: float) -> float:
        try:
            lam_max = _safe_max_1d(np.linalg.eigvalsh(S))
            return float(mul * np.sqrt(max(1e-12, lam_max)))
        except (np.linalg.LinAlgError, FloatingPointError, ValueError, TypeError):
            return float(mul * 3.0)

    def _apply_deny(
        self,
        pts: np.ndarray,
        ids: np.ndarray,
        base_cost: np.ndarray,
        mode: Optional[str] = None,
        penalty: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if ids.size == 0 or not self._deny:
            return pts, ids, base_cost
        mode = (self._deny_mode if mode is None else mode).lower()
        penalty = self._deny_penalty if penalty is None else float(penalty)
        if ids.size <= 16:
            deny_mask = np.fromiter((int(h) in self._deny for h in ids), dtype=bool, count=len(ids))
        else:
            deny_arr = np.fromiter((h for h in self._deny), dtype=np.int64, count=len(self._deny))
            deny_mask = np.isin(ids, deny_arr, assume_unique=False)
        if mode.startswith("hard"):
            keep = ~deny_mask
            if not np.any(keep):
                return (
                    np.empty((0, 3), dtype=pts.dtype),
                    np.array([], dtype=ids.dtype),
                    np.empty(0, dtype=base_cost.dtype),
                )
            return pts[keep], ids[keep], base_cost[keep]
        return pts, ids, base_cost + deny_mask.astype(base_cost.dtype) * penalty
