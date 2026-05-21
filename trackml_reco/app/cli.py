from __future__ import annotations

import argparse

from trackml_reco.app.constants import BRANCHER_KEYS


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line interface for TrackML reconstruction runs."""
    p = argparse.ArgumentParser(description="Run refactored track building on TrackML event(s).")
    p.add_argument(
        "-f",
        "--file",
        type=str,
        default="train_1.zip",
        help=(
            "Input TrackML .zip event, a directory containing *.zip, or a glob "
            "(e.g. data/train_*.zip). Default: train_1.zip"
        ),
    )
    p.add_argument(
        "-n",
        "--n-events",
        type=int,
        default=1,
        help=(
            "Number of events to run. When --file is a directory or glob, take the "
            "first N matches (natural order). When --file is a single zip, start at "
            "that file and continue through its siblings. Default: 1."
        ),
    )
    p.add_argument("-p", "--pt", type=float, default=2.0, help="Minimum pT threshold in GeV.")
    p.add_argument("-d", "--debug-n", type=int, default=None, help="Only process this many seeds.")
    p.add_argument("--plot", action="store_true", default=False, help="Show seed/track plots.")
    p.add_argument("--no-plot", dest="plot", action="store_false", help="Disable plotting.")
    p.add_argument(
        "--extra-plots",
        action="store_true",
        default=False,
        help="Display extra presentation plots.",
    )
    p.add_argument(
        "--parallel",
        action="store_true",
        default=False,
        help="Enable collaborative parallel track building.",
    )
    p.add_argument(
        "-b",
        "--brancher",
        type=str,
        choices=BRANCHER_KEYS,
        default="ekf",
        metavar="BRANCHER",
        help="Branching strategy: ekf | astar | aco | pso | sa | ga | hungarian.",
    )
    p.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to JSON config with per-brancher settings.",
    )
    p.add_argument("--profile", action="store_true", default=False, help="Enable cProfile.")
    p.add_argument("--profile-out", type=str, default=None, help="Write pstats text to this file.")
    p.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging.")

    p.add_argument(
        "--optimize",
        action="store_true",
        default=False,
        help="Run parameter optimization for the selected brancher.",
    )
    p.add_argument(
        "--opt-metric",
        type=str,
        default="mse",
        help="Objective metric to minimize (mse, rmse, recall, precision, f1, pct_hits, score).",
    )
    p.add_argument("--opt-iterations", type=int, default=40, help="Optimization iterations.")
    p.add_argument("--opt-n-init", type=int, default=10, help="Initial random points.")
    p.add_argument(
        "--opt-space", type=str, default="param_space.json", help="Parameter space JSON."
    )
    p.add_argument(
        "--opt-max-seeds", type=int, default=200, help="Max seeds per optimization eval."
    )
    p.add_argument(
        "--opt-parallel",
        action="store_true",
        default=False,
        help="Use CollaborativeParallelTrackBuilder in optimization.",
    )
    p.add_argument(
        "--opt-parallel-time-budget",
        type=float,
        default=None,
        help="Per-seed time budget if --opt-parallel.",
    )
    p.add_argument("--opt-seed", type=int, default=None, help="Optimizer random seed.")
    p.add_argument("--opt-out", type=str, default=None, help="Write best full config JSON.")
    p.add_argument("--opt-history", type=str, default=None, help="Write CSV trial history.")
    p.add_argument(
        "--opt-skopt-kind",
        type=str,
        default="auto",
        choices=("auto", "gp", "forest", "gbrt", "random"),
        help="skopt backend to use if available.",
    )
    p.add_argument("--opt-plot", type=str, default=None, help="Path for optimization history plot.")
    p.add_argument(
        "--opt-aggregator",
        type=str,
        default="mean",
        choices=("mean", "median", "min", "max"),
        help="Aggregator for per-track metrics during optimization.",
    )
    p.add_argument(
        "--opt-n-best-tracks",
        type=int,
        default=0,
        help="If >0, aggregate metric over best N tracks; 0 uses all tracks.",
    )
    p.add_argument(
        "--opt-tol",
        type=float,
        default=0.005,
        help="Hit-matching tolerance for efficiency metrics.",
    )
    return p


__all__ = ["build_parser"]
