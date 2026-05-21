from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import time
import tracemalloc
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from bench.fixtures import make_brancher_fixture, make_hit_pool_fixture
from trackml_reco.branchers.ekf import HelixEKFBrancher
from trackml_reco.branchers.template_brancher import HelixEKFTemplateBrancher
from trackml_reco.metrics import compute_metrics
from trackml_reco.track_builder import TrackBuilder

DEFAULT_ARTIFACTS_DIR = Path("bench/artifacts")


def _scenario_gating(repeats: int) -> Callable[[], None]:
    fx = make_brancher_fixture(n_layers=6, cands_per_layer=14, seed=19)
    br = HelixEKFTemplateBrancher(
        trees=fx.trees,
        layer_surfaces=fx.layer_surfaces,
        noise_std=0.1,
        max_cands=16,
        step_candidates=8,
        gate_multiplier=8.0,
    )
    x_pred = np.array([0.24, 0.03, 0.30, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    S = np.eye(3, dtype=np.float64) * 0.05
    layer = fx.layers[0]

    def _run() -> None:
        for _ in range(max(1, int(repeats))):
            br._layer_topk_candidates(x_pred, S, layer, k=5, depth_frac=0.3)

    return _run


def _scenario_seeds(repeats: int) -> Callable[[], None]:
    fixture = make_hit_pool_fixture(n_particles=220, n_layers=8, duplicates_per_layer=2, seed=123)
    builder = TrackBuilder(
        fixture.hit_pool,
        HelixEKFBrancher,
        {
            "layer_surfaces": fixture.layer_surfaces,
            "num_branches": 4,
            "survive_top": 2,
            "max_cands": 8,
            "step_candidates": 3,
            "gate_multiplier": 8.0,
        },
    )

    def _run() -> None:
        for _ in range(max(1, int(repeats))):
            builder.build_seeds_from_truth(max_seeds=200, jitter_sigma=0.0)

    return _run


def _scenario_metrics(repeats: int) -> Callable[[], None]:
    rng = np.random.default_rng(20260421)
    P = rng.normal(size=(300, 3)).astype(np.float64)
    T = (P + rng.normal(scale=0.01, size=(300, 3))).astype(np.float64)

    def _run() -> None:
        for _ in range(max(1, int(repeats))):
            compute_metrics(P, T, tol=0.05)

    return _run


def _scenario_brancher_ekf(repeats: int) -> Callable[[], None]:
    fx = make_brancher_fixture(n_layers=6, cands_per_layer=12, seed=19)
    br = HelixEKFBrancher(
        trees=fx.trees,
        layer_surfaces=fx.layer_surfaces,
        noise_std=0.1,
        num_branches=6,
        survive_top=3,
        max_cands=8,
        step_candidates=3,
        gate_multiplier=8.0,
    )
    br.run(fx.seed_xyz, fx.layers, fx.t, plot_tree=False)

    def _run() -> None:
        for _ in range(max(1, int(repeats))):
            br.run(fx.seed_xyz, fx.layers, fx.t, plot_tree=False)

    return _run


SCENARIOS: Dict[str, Callable[[int], Callable[[], None]]] = {
    "gating": _scenario_gating,
    "seeds": _scenario_seeds,
    "metrics": _scenario_metrics,
    "brancher_ekf": _scenario_brancher_ekf,
}


def _profile_once(
    name: str, fn: Callable[[], None], artifacts_dir: Path, top_n: int
) -> Dict[str, float]:
    profiler = cProfile.Profile()
    tracemalloc.start()

    t0 = time.perf_counter()
    profiler.enable()
    fn()
    profiler.disable()
    elapsed = time.perf_counter() - t0

    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumtime")
    stats.print_stats(max(1, int(top_n)))

    out_txt = artifacts_dir / f"profile_{name}.txt"
    out_txt.write_text(stream.getvalue(), encoding="utf-8")

    return {
        "elapsed_s": float(elapsed),
        "current_mb": float(current_bytes) / (1024.0 * 1024.0),
        "peak_mb": float(peak_bytes) / (1024.0 * 1024.0),
    }


def run_profiles(
    *,
    scenario: str = "all",
    repeats: int = 300,
    top_n: int = 30,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> Dict[str, Dict[str, float]]:
    """Run hotspot profiling scenarios and write text/JSON artifacts."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if scenario == "all":
        selected = list(SCENARIOS.keys())
    else:
        if scenario not in SCENARIOS:
            raise KeyError(f"Unknown scenario: {scenario}")
        selected = [scenario]

    out: Dict[str, Dict[str, float]] = {}
    for name in selected:
        fn = SCENARIOS[name](repeats)
        out[name] = _profile_once(name, fn, artifacts_dir, top_n)

    (artifacts_dir / "profile_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Profile LP5 performance hotspots.")
    parser.add_argument(
        "--scenario",
        type=str,
        choices=["all", *SCENARIOS.keys()],
        default="all",
        help="Which profile scenario to run.",
    )
    parser.add_argument(
        "--repeats", type=int, default=300, help="Inner-loop repetitions per scenario."
    )
    parser.add_argument(
        "--top", type=int, default=30, help="Top cumulative functions to keep in each report."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory where profile artifacts are written.",
    )
    args = parser.parse_args(argv)

    result = run_profiles(
        scenario=str(args.scenario),
        repeats=int(args.repeats),
        top_n=int(args.top),
        artifacts_dir=Path(args.artifacts_dir),
    )

    print(f"[profile] scenarios={','.join(result.keys())}")
    print(f"[profile] artifacts={Path(args.artifacts_dir).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
