from __future__ import annotations

import logging
import os


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )


def apply_plotting_guard(enable_plots: bool) -> None:
    """Enable headless-safe plotting behavior when plotting is disabled."""
    if enable_plots:
        return
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        import matplotlib
        import matplotlib.pyplot as _plt  # noqa: WPS433
    except Exception:
        # Matplotlib is optional in LP2; headless mode is already enforced via env.
        return
    matplotlib.use("Agg", force=True)
    _plt.ioff()
    _plt.show = lambda *a, **k: None


__all__ = ["setup_logging", "apply_plotting_guard"]
