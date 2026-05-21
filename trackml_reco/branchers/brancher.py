"""Compatibility facade for the refactored brancher architecture.

This module now composes brancher behavior from focused components:
- :mod:`trackml_reco.branchers.base` for base abstractions and state management
- :mod:`trackml_reco.branchers.ekf_math` for EKF dynamics and propagation
- :mod:`trackml_reco.branchers.gating` for candidate gating and deny-lists
- :mod:`trackml_reco.branchers.geometry` for geometry helpers
"""

from trackml_reco.branchers.base import BrancherBase, MathBackend
from trackml_reco.branchers.ekf_math import EKFMathMixin
from trackml_reco.branchers.gating import CandidateGatingMixin
from trackml_reco.branchers.geometry import GeometryMixin


class Brancher(EKFMathMixin, CandidateGatingMixin, GeometryMixin, BrancherBase):
    """Composite abstract base class for all branchers."""

    pass


__all__ = ["MathBackend", "Brancher"]
