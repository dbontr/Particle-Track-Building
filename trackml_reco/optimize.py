"""Deprecated compatibility module for optimization APIs.

Canonical optimization modules live under :mod:`trackml_reco.optimization`.
"""

from __future__ import annotations

import warnings

from trackml_reco.optimization.core import *  # noqa: F401,F403
from trackml_reco.optimization.core import OptResult, evaluate_once, optimize_brancher

warnings.warn(
    "trackml_reco.optimize is deprecated; import from trackml_reco.optimization instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["OptResult", "evaluate_once", "optimize_brancher"]
