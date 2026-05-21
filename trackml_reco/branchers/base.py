import abc
import logging
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from trackml_reco.ekf_kernels import (
    chi2_batch as _chi2_batch_default,
    kalman_gain as _kalman_gain_default,
)


class MathBackend:
    """Pluggable numeric backend for EKF kernels."""

    __slots__ = ("chi2_batch", "kalman_gain")

    def __init__(
        self,
        chi2_batch: Callable[[np.ndarray, np.ndarray], np.ndarray] = _chi2_batch_default,
        kalman_gain: Callable[
            [np.ndarray, np.ndarray, np.ndarray], np.ndarray
        ] = _kalman_gain_default,
    ) -> None:
        self.chi2_batch = chi2_batch
        self.kalman_gain = kalman_gain


class BrancherBase(abc.ABC):
    """Core brancher state and shared base behavior."""

    __slots__ = (
        "trees",
        "layers",
        "noise_std",
        "B_z",
        "max_cands",
        "step_candidates",
        "state_dim",
        "dtype",
        "R",
        "Q0",
        "_H",
        "_I",
        "_deny",
        "_deny_mode",
        "_deny_penalty",
        "_rng",
        "layer_surfaces",
        "gate_multiplier",
        "gate_tighten",
        "ball_k_fallback",
        "_backend",
        "__dict__",
        "__weakref__",
    )

    def __init__(
        self,
        trees: Dict[Tuple[int, int], Tuple[cKDTree, np.ndarray, np.ndarray]],
        layers: List[Tuple[int, int]],
        noise_std: float = 2.0,
        B_z: float = 0.002,
        max_cands: int = 10,
        step_candidates: int = 5,
        dtype: np.dtype = np.float64,
        gate_multiplier: float = 3.0,
        gate_tighten: float = 0.15,
        ball_k_fallback: int = 512,
        backend: Optional[MathBackend] = None,
    ) -> None:
        self.trees = trees
        self.layers = layers
        self.noise_std = float(noise_std)
        self.B_z = float(B_z)
        self.max_cands = int(max_cands)
        self.step_candidates = int(step_candidates)
        self.dtype = np.dtype(dtype)
        self.gate_multiplier = float(gate_multiplier)
        self.gate_tighten = float(gate_tighten)
        self.ball_k_fallback = int(ball_k_fallback)
        self._backend = backend or MathBackend()

        self.state_dim = 7
        self.R = (self.noise_std**2) * np.eye(3, dtype=self.dtype)
        self.Q0 = np.diag([1e-4] * 3 + [1e-5] * 3 + [1e-6]).astype(self.dtype) * self.noise_std

        self._H = np.zeros((3, self.state_dim), dtype=self.dtype)
        self._H[0, 0] = self._H[1, 1] = self._H[2, 2] = 1.0
        self._I = np.eye(self.state_dim, dtype=self.dtype)

        self._deny: set[int] = set()
        self._deny_mode = "hard"
        self._deny_penalty = 50.0

        self._rng = np.random.default_rng(None)
        self.layer_surfaces: Dict[Any, dict] = {}
        self.log = logging.getLogger(self.__class__.__name__)

    def set_rng(self, seed: Optional[int]) -> None:
        self._rng = np.random.default_rng(seed)

    def set_backend(self, backend: MathBackend) -> None:
        self._backend = backend

    def set_deny_hits(
        self, hits: Optional[Sequence[int]], mode: str = "hard", penalty: float = 50.0
    ) -> None:
        self._deny = set(int(h) for h in (hits or []))
        self._deny_mode = str(mode)
        self._deny_penalty = float(penalty)

    @lru_cache(maxsize=None)
    def _H_cached(self):
        return self.H_jac(None)

    def H_jac(self, _: np.ndarray) -> np.ndarray:
        return self._H

    @abc.abstractmethod
    def run(self, *args, **kwargs):
        raise NotImplementedError
