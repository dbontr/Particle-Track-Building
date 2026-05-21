from __future__ import annotations

import numpy as np

from trackml_reco.ekf_kernels import (
    _chi2_batch_numpy,
    _kalman_gain_numpy,
    chi2_batch,
    chi2_batch_factored,
    factor_S,
    kalman_gain,
    kalman_gain_factored,
)


def _spd3(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    return A @ A.T + np.eye(3) * 1e-2


def test_factor_s_handles_near_non_spd_input() -> None:
    S = np.array(
        [[1.0, 2.0, 3.0], [2.0, 1.0, 2.0], [3.0, 2.0, 1.0]],
        dtype=np.float64,
    )
    L = factor_S(S)
    assert L.shape == (3, 3)
    assert np.all(np.isfinite(L))


def test_chi2_batch_matches_factored_path() -> None:
    rng = np.random.default_rng(1)
    diff = rng.normal(size=(16, 3)).astype(np.float64)
    S = _spd3(seed=11)

    L = factor_S(S)
    v1 = chi2_batch(diff, S)
    v2 = chi2_batch_factored(diff, L)
    assert np.allclose(v1, v2, atol=1e-9, rtol=1e-7)


def test_kalman_gain_matches_factored_path() -> None:
    rng = np.random.default_rng(2)
    P_pred = rng.normal(size=(7, 7)).astype(np.float64)
    P_pred = P_pred @ P_pred.T + np.eye(7) * 1e-2

    H = np.zeros((3, 7), dtype=np.float64)
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    H[2, 2] = 1.0

    S = H @ P_pred @ H.T + np.eye(3) * 0.1
    L = factor_S(S)

    K1 = kalman_gain(P_pred, H, S)
    K2 = kalman_gain_factored(P_pred, H, L)
    assert np.allclose(K1, K2, atol=1e-9, rtol=1e-7)


def test_numpy_fallback_equivalence_paths() -> None:
    rng = np.random.default_rng(3)
    diff = rng.normal(size=(12, 3)).astype(np.float64)
    S = _spd3(seed=22)

    H = np.zeros((3, 7), dtype=np.float64)
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0
    P_pred = np.eye(7, dtype=np.float64) * 0.5

    chi_public = chi2_batch(diff, S)
    chi_numpy = _chi2_batch_numpy(diff, S)
    assert np.allclose(chi_public, chi_numpy, atol=1e-9, rtol=1e-7)

    K_public = kalman_gain(P_pred, H, S)
    K_numpy = _kalman_gain_numpy(P_pred, H, S)
    assert np.allclose(K_public, K_numpy, atol=1e-9, rtol=1e-7)
