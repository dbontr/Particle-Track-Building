from typing import Callable, Tuple

import numpy as np

from trackml_reco.exceptions import RECOVERABLE_SURFACE_EXCEPTIONS, SurfacePropagationError


class GeometryMixin:
    """Surface-intersection and local-coordinate utilities."""

    @staticmethod
    def _newton_fast(
        f: Callable[[float], float],
        df: Callable[[float], float],
        x0: float,
        *,
        tol: float = 1e-6,
        maxiter: int = 12,
    ) -> float:
        """Small-footprint Newton solver optimized for brancher hot paths."""
        x = float(x0)
        if not np.isfinite(x):
            x = 1.0

        fx = float(f(x))
        for _ in range(max(1, int(maxiter))):
            if abs(fx) <= float(tol):
                return x

            dfx = float(df(x))
            if not np.isfinite(dfx) or abs(dfx) < 1e-12:
                eps = 1e-5 * max(1.0, abs(x))
                fx_eps = float(f(x + eps))
                dfx = (fx_eps - fx) / eps if np.isfinite(fx_eps) else 0.0
                if abs(dfx) < 1e-12:
                    # Derivative collapsed; take a bounded directional step.
                    step = -np.sign(fx) * max(1e-3, 0.1 * max(1.0, abs(x)))
                else:
                    step = -fx / dfx
            else:
                step = -fx / dfx

            if not np.isfinite(step):
                break
            max_step = 2.0 * max(1.0, abs(x))
            if abs(step) > max_step:
                step = np.sign(step) * max_step

            x_new = x + step
            if not np.isfinite(x_new):
                break
            fx_new = float(f(x_new))

            # Lightweight damping when the update does not improve.
            if np.isfinite(fx_new) and abs(fx_new) > abs(fx) * 0.95:
                x_new = x + 0.5 * step
                fx_new = float(f(x_new))

            x, fx = x_new, fx_new

        if np.isfinite(fx) and abs(fx) <= max(1e-4, 10.0 * float(tol)):
            return x
        raise ValueError("Surface root solve did not converge.")

    def _solve_dt_to_surface(self, x0: np.ndarray, surf: dict, dt_init: float = 1.0) -> float:
        x0 = np.asarray(x0, dtype=self.dtype)
        surf_type = str(surf.get("type", "")).lower()
        try:
            if surf_type == "disk":
                n = np.asarray(surf["n"], self.dtype)
                p = np.asarray(surf["p"], self.dtype)

                # Fast path for common z-plane disks (n ~= [0,0,1]).
                if abs(float(n[0])) < 1e-12 and abs(float(n[1])) < 1e-12:
                    vz = float(x0[5])
                    if abs(vz) >= 1e-12:
                        dt = (float(p[2]) - float(x0[2])) / vz
                        if np.isfinite(dt):
                            return float(dt)

                def f(dt: float) -> float:
                    return (self.propagate(x0, dt)[:3] - p).dot(n)

                def df(dt: float) -> float:
                    # Under the brancher kinematics, state[3:6] is the local velocity.
                    return float(np.dot(self.propagate(x0, dt)[3:6], n))

            elif surf_type == "cylinder":
                R = float(surf["R"])

                def f(dt: float) -> float:
                    xyt = self.propagate(x0, dt)[:2]
                    return np.hypot(xyt[0], xyt[1]) - R

                def df(dt: float) -> float:
                    st = self.propagate(x0, dt)
                    xy = st[:2]
                    vxy = st[3:5]
                    norm_xy = float(np.hypot(xy[0], xy[1]))
                    if norm_xy < 1e-12:
                        return 0.0
                    return float((xy[0] * vxy[0] + xy[1] * vxy[1]) / norm_xy)

            else:
                raise ValueError(f"Unsupported surface type: {surf_type!r}")

            return float(self._newton_fast(f, df, float(dt_init), maxiter=12, tol=1e-6))
        except RECOVERABLE_SURFACE_EXCEPTIONS as exc:
            raise SurfacePropagationError(
                f"Failed to propagate to {surf_type or 'unknown'} surface."
            ) from exc

    def to_local_frame_jac(self, plane_normal: np.ndarray) -> np.ndarray:
        w = np.asarray(plane_normal, dtype=self.dtype)
        w = w / np.linalg.norm(w)
        arbitrary = (
            np.array([1, 0, 0], dtype=self.dtype)
            if abs(w[0]) < 0.9
            else np.array([0, 1, 0], dtype=self.dtype)
        )
        u = np.cross(arbitrary, w)
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
        return np.vstack([u, v]).astype(self.dtype, copy=False)

    def to_local_frame(
        self,
        pos: np.ndarray,
        cov: np.ndarray,
        plane_normal: np.ndarray,
        plane_point: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        H = self.to_local_frame_jac(plane_normal)
        meas = H @ (np.asarray(pos, self.dtype) - np.asarray(plane_point, self.dtype))
        cov_local = H @ np.asarray(cov, self.dtype)[:3, :3] @ H.T
        return meas, cov_local
