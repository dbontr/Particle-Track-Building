from __future__ import annotations

import numpy as np


class TrackRecoError(RuntimeError):
    """Base error for reconstruction failures."""


class SurfacePropagationError(TrackRecoError):
    """Raised when geometric propagation to a detector surface fails."""


class BrancherExecutionError(TrackRecoError):
    """Raised when a brancher task fails irrecoverably."""


RECOVERABLE_SURFACE_EXCEPTIONS = (
    RuntimeError,
    ValueError,
    OverflowError,
    ZeroDivisionError,
    FloatingPointError,
    np.linalg.LinAlgError,
)


RECOVERABLE_BRANCHER_EXCEPTIONS = (
    SurfacePropagationError,
    ValueError,
    OverflowError,
    ZeroDivisionError,
    FloatingPointError,
    np.linalg.LinAlgError,
)

