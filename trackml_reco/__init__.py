"""Public API surface for trackml_reco.

LP2 intentionally narrows eager imports to keep core usage lightweight and
headless-safe. Plotting helpers remain available via lazy/deprecated access.
"""

from __future__ import annotations

import importlib
import warnings

from .data import load_and_preprocess
from .metrics import branch_hit_stats, branch_mse, compute_metrics
from .optimization import optimize_brancher
from .parallel_track_builder import CollaborativeParallelTrackBuilder
from .track_builder import TrackBuilder
from .trees import build_layer_trees

from .branchers.aco import HelixEKFACOBrancher
from .branchers.astar import HelixEKFAStarBrancher
from .branchers.brancher import Brancher
from .branchers.ekf import HelixEKFBrancher
from .branchers.ga import HelixEKFGABrancher
from .branchers.hungarian import HelixEKFHungarianBrancher
from .branchers.pso import HelixEKFPSOBrancher
from .branchers.sa import HelixEKFSABrancher

__all__ = [
    "load_and_preprocess",
    "build_layer_trees",
    "TrackBuilder",
    "CollaborativeParallelTrackBuilder",
    "Brancher",
    "HelixEKFBrancher",
    "HelixEKFAStarBrancher",
    "HelixEKFACOBrancher",
    "HelixEKFPSOBrancher",
    "HelixEKFSABrancher",
    "HelixEKFGABrancher",
    "HelixEKFHungarianBrancher",
    "compute_metrics",
    "branch_mse",
    "branch_hit_stats",
    "optimize_brancher",
]

_DEPRECATED_LAZY_EXPORTS = {
    "plot_extras": ("trackml_reco.plotting", "plot_extras"),
    "plot_seeds": ("trackml_reco.plotting", "plot_seeds"),
    "plot_best_track_3d": ("trackml_reco.plotting", "plot_best_track_3d"),
    "check_seed_and_plot": ("trackml_reco.plotting", "check_seed_and_plot"),
    "plot_hits_colored_by_layer": ("trackml_reco.plotting", "plot_hits_colored_by_layer"),
    "plot_layer_boundaries": ("trackml_reco.plotting", "plot_layer_boundaries"),
    "plot_track_building_debug": ("trackml_reco.plotting", "plot_track_building_debug"),
    "plot_truth_paths_rz": ("trackml_reco.plotting", "plot_truth_paths_rz"),
    "plot_truth_paths_3d": ("trackml_reco.plotting", "plot_truth_paths_3d"),
    "plot_seed_paths_rz": ("trackml_reco.plotting", "plot_seed_paths_rz"),
    "plot_seed_paths_3d": ("trackml_reco.plotting", "plot_seed_paths_3d"),
    "plot_branches": ("trackml_reco.plotting", "plot_branches"),
    "random_solution": ("trackml_reco.utils", "random_solution"),
    "drop_hits": ("trackml_reco.utils", "drop_hits"),
    "shuffle_hits": ("trackml_reco.utils", "shuffle_hits"),
    "jitter_seed_points": ("trackml_reco.utils", "jitter_seed_points"),
    "_make_submission": ("trackml_reco.utils", "_make_submission"),
}


def __getattr__(name: str):
    if name in _DEPRECATED_LAZY_EXPORTS:
        module_name, attr_name = _DEPRECATED_LAZY_EXPORTS[name]
        warnings.warn(
            f"trackml_reco.{name} is deprecated from package root; import {module_name}.{attr_name} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'trackml_reco' has no attribute '{name}'")
