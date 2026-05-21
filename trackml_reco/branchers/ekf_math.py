from typing import Optional, Tuple

import numpy as np


class EKFMathMixin:
    """EKF prediction/update and helical state propagation helpers."""

    def _ekf_predict(self, state: np.ndarray, cov: np.ndarray, dt: float):
        H = self._H_cached()
        F = self.compute_F(state, dt)
        x_pred = self.propagate(state, dt)
        P_pred = F @ cov @ F.T + self.Q0 * dt
        S = H @ P_pred @ H.T + self.R
        return x_pred, P_pred, S, H

    def _ekf_update_meas(
        self,
        x_pred: np.ndarray,
        P_pred: np.ndarray,
        z: np.ndarray,
        H: np.ndarray,
        S: np.ndarray,
    ):
        K = self._backend.kalman_gain(P_pred, H, S)
        x_upd = x_pred + K @ (z - x_pred[:3])
        P_upd = (self._I - K @ H) @ P_pred
        return x_upd, P_upd

    def ekf_predict(
        self, x: np.ndarray, P: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_pred, P_pred, S, _ = self._ekf_predict(
            np.asarray(x, self.dtype), self._safe_cov2d(P), float(dt)
        )
        return x_pred, P_pred, S

    def ekf_update(
        self,
        x_pred: np.ndarray,
        P_pred: np.ndarray,
        z: np.ndarray,
        S: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        H = self._H_cached()
        if S is None:
            S = H @ P_pred @ H.T + self.R
        return self._ekf_update_meas(x_pred, P_pred, np.asarray(z, self.dtype), H, S)

    def _safe_cov2d(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=self.dtype)
        return P if P.ndim == 2 else np.atleast_2d(P)

    def compute_F(self, x: np.ndarray, dt: float) -> np.ndarray:
        x = np.asarray(x, dtype=self.dtype)
        dt = float(dt)
        vx, vy, vz, kappa = x[3], x[4], x[5], x[6]
        p_t = np.hypot(vx, vy)
        omega = self.B_z * kappa * p_t
        theta = omega * dt
        F = self._I.copy()
        if abs(omega) < 1e-6:
            F[0, 3] = F[1, 4] = F[2, 5] = dt
            return F
        c, s = np.cos(theta), np.sin(theta)
        F[0, 3] = c * dt - s / omega
        F[1, 3] = s * dt + (1 - c) / omega
        F[0, 4] = -s * dt - (1 - c) / omega
        F[1, 4] = c * dt - s / omega
        F[2, 5] = dt
        if abs(theta) < 1e-3:
            F[0, 6] = -0.5 * self.B_z * p_t * dt * dt
            F[1, 6] = 0.5 * self.B_z * p_t * dt * dt
        else:
            F[0, 6] = (vy / kappa) * (s / omega - c * dt)
            F[1, 6] = (vx / kappa) * (-(1 - c) / omega + s * dt)
        F[3, 3], F[4, 4], F[5, 5], F[3, 4], F[4, 3] = c, c, 1.0, -s, s
        F[3, 6] = (-s * vx + c * vy) * self.B_z * dt * p_t
        F[4, 6] = (-c * vx - s * vy) * self.B_z * dt * p_t
        return F

    def propagate(self, x: np.ndarray, dt: float) -> np.ndarray:
        x = np.asarray(x, dtype=self.dtype)
        dt = float(dt)
        vx, vy, vz, kappa = x[3], x[4], x[5], x[6]
        p_t = np.hypot(vx, vy)
        omega = self.B_z * kappa * p_t
        if abs(omega) < 1e-6:
            dx = np.array([vx, vy, vz], dtype=self.dtype) * dt
            return x + np.hstack([dx, np.zeros(4, dtype=self.dtype)])
        theta = omega * dt
        c, s = np.cos(theta), np.sin(theta)
        vx2 = c * vx - s * vy
        vy2 = s * vx + c * vy
        pos2 = x[:3] + np.array([vx2, vy2, vz], dtype=self.dtype) * dt
        return np.hstack([pos2, np.array([vx2, vy2, vz, kappa], dtype=self.dtype)])

    def _estimate_seed_helix(
        self, seed_xyz: np.ndarray, dt: float, B_z: float
    ) -> Tuple[np.ndarray, float]:
        seed_xyz = np.asarray(seed_xyz, dtype=self.dtype)
        s0, s1, s2 = seed_xyz
        d1, d2, d02 = s1 - s0, s2 - s1, s2 - s0
        n1, n2, n02 = np.linalg.norm(d1), np.linalg.norm(d2), np.linalg.norm(d02)
        if min(n1, n2, n02) < 1e-6:
            return (s2 - s0) / (2 * dt), 0.0
        cr = np.cross(d1, d2)
        kappa = 2 * np.linalg.norm(cr) / (n1 * n2 * n02)
        if cr[2] * B_z < 0:
            kappa = -kappa
        t = d1 / n1 + d2 / n2
        tn = np.linalg.norm(t)
        t = d2 / n2 if tn < 1e-6 else t / tn
        v0 = t * (n2 / dt)
        return v0.astype(self.dtype), float(kappa)
