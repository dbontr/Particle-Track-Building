from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import numpy.core._methods as np_methods
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import chi2 as chi2_dist

from trackml_reco.app.constants import BRANCHER_MAP
from trackml_reco.branchers.ekf import HelixEKFBrancher
from trackml_reco.ekf_kernels import (
    NUMBA_OK,
    _chi2_batch_numpy,
    _kalman_gain_numpy,
    chi2_batch,
    factor_S,
    kalman_gain,
)
from trackml_reco.exceptions import RECOVERABLE_BRANCHER_EXCEPTIONS, BrancherExecutionError
from trackml_reco.metrics import compute_metrics

BENCHMARKS_FILE = Path("validation/benchmarks.json")
DEFAULT_ARTIFACTS_DIR = Path("validation/artifacts")

BRANCHER_RUN_KWARGS: Dict[str, Dict[str, Any]] = {
    "ekf": {
        "num_branches": 4,
        "survive_top": 2,
        "max_cands": 8,
        "step_candidates": 3,
        "gate_multiplier": 8.0,
    },
    "astar": {
        "max_cands": 8,
        "step_candidates": 3,
        "beam_width": 3,
        "gate_multiplier": 8.0,
        "angle_weight": 0.0,
        "curvature_weight": 0.0,
        "trend_weight": 0.0,
        "perp_weight": 0.0,
        "flip_weight": 0.0,
    },
    "aco": {
        "n_ants": 4,
        "n_iters": 1,
        "max_cands": 8,
        "step_candidates": 3,
        "gate_multiplier": 8.0,
        "alpha": 1.0,
        "beta": 1.0,
    },
    "pso": {
        "n_particles": 4,
        "n_iters": 2,
        "max_cands": 8,
        "step_candidates": 3,
        "gate_multiplier": 8.0,
        "patience": 1,
    },
    "sa": {
        "n_iters": 30,
        "max_cands": 8,
        "step_candidates": 3,
        "gate_multiplier": 8.0,
        "max_no_improve": 5,
        "time_budget_s": 0.25,
    },
    "ga": {
        "pop_size": 8,
        "n_gens": 3,
        "max_cands": 8,
        "step_candidates": 3,
        "patience": 1,
    },
    "hungarian": {
        "max_cands": 8,
        "beam_size": 2,
        "step_candidates": 3,
        "gate_multiplier": 8.0,
    },
}

FULL_BRANCHERS = ["ekf", "astar", "aco", "pso", "sa", "ga", "hungarian"]
QUICK_BRANCHERS = ["ekf", "astar", "hungarian"]
BASELINE_METHODS = ["random_baseline", "nearest_neighbor_baseline", "ekf_baseline"]


def _patch_numpy_reduction_initials() -> None:
    """Normalize foreign _NoValue sentinels in environments with NumPy reloads."""
    if getattr(np_methods, "_trackml_validation_patch", False):
        return
    np_no_value = getattr(np, "_NoValue", object())
    method_no_value = getattr(np_methods, "_NoValue", np_no_value)
    no_value_type = type(np_no_value)
    orig_amin = np_methods._amin
    orig_amax = np_methods._amax
    initial_sentinel = object()

    def _normalize(initial: object) -> object:
        if isinstance(initial, no_value_type):
            return method_no_value
        t = type(initial)
        if t.__name__ == "_NoValueType":
            return method_no_value
        if str(initial) == "<no value>":
            return method_no_value
        return initial

    def _amin(
        a: Any,
        axis: Any = None,
        out: Any = None,
        keepdims: bool = False,
        initial: object = initial_sentinel,
        where: Any = True,
    ) -> Any:
        initial_value = method_no_value if initial is initial_sentinel else _normalize(initial)
        return orig_amin(
            a,
            axis=axis,
            out=out,
            keepdims=keepdims,
            initial=initial_value,
            where=where,
        )

    def _amax(
        a: Any,
        axis: Any = None,
        out: Any = None,
        keepdims: bool = False,
        initial: object = initial_sentinel,
        where: Any = True,
    ) -> Any:
        initial_value = method_no_value if initial is initial_sentinel else _normalize(initial)
        return orig_amax(
            a,
            axis=axis,
            out=out,
            keepdims=keepdims,
            initial=initial_value,
            where=where,
        )

    np_methods._amin = _amin
    np_methods._amax = _amax
    np_methods._trackml_validation_patch = True  # type: ignore[attr-defined]


def _safe_min_1d(arr: np.ndarray) -> float:
    flat = np.asarray(arr, dtype=np.float64).ravel()
    if flat.size == 0:
        raise ValueError("Cannot compute minimum of empty array.")
    out = float(flat[0])
    for idx in range(1, flat.size):
        v = float(flat[idx])
        if v < out:
            out = v
    return out


def _safe_max_1d(arr: np.ndarray) -> float:
    flat = np.asarray(arr, dtype=np.float64).ravel()
    if flat.size == 0:
        raise ValueError("Cannot compute maximum of empty array.")
    out = float(flat[0])
    for idx in range(1, flat.size):
        v = float(flat[idx])
        if v > out:
            out = v
    return out


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    description: str
    n_layers: int
    cands_per_layer: int
    noise_sigma: float
    clutter_sigma: float
    seed: int
    tol: float
    expected_ranges: Mapping[str, Mapping[str, float]]


@dataclass(frozen=True)
class BenchmarkEvent:
    spec: BenchmarkSpec
    trees: Dict[Tuple[int, int], Tuple[cKDTree, np.ndarray, np.ndarray]]
    layer_surfaces: Dict[Tuple[int, int], dict]
    layers: List[Tuple[int, int]]
    seed_xyz: np.ndarray
    t: np.ndarray
    truth_points: np.ndarray
    truth_hit_ids: np.ndarray
    noise_sigma: float


@dataclass(frozen=True)
class TrackResult:
    method: str
    traj: np.ndarray
    hit_ids: np.ndarray
    score: float
    runtime_s: float
    status: str
    error: str


def _load_benchmark_specs(path: Path) -> tuple[list[BenchmarkSpec], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    specs = []
    for raw in payload["benchmarks"]:
        specs.append(
            BenchmarkSpec(
                name=str(raw["name"]),
                description=str(raw["description"]),
                n_layers=int(raw["n_layers"]),
                cands_per_layer=int(raw["cands_per_layer"]),
                noise_sigma=float(raw["noise_sigma"]),
                clutter_sigma=float(raw["clutter_sigma"]),
                seed=int(raw["seed"]),
                tol=float(raw["tol"]),
                expected_ranges=dict(raw["expected_ranges"]),
            )
        )
    return specs, str(payload["sensitivity_reference"])


def _build_event(
    spec: BenchmarkSpec,
    *,
    noise_sigma: float | None = None,
    sparsity: float = 1.0,
    seed_offset: int = 0,
) -> BenchmarkEvent:
    sigma = float(spec.noise_sigma if noise_sigma is None else noise_sigma)
    rng = np.random.default_rng(spec.seed + int(seed_offset))
    n_cands = max(2, int(round(spec.cands_per_layer * float(sparsity))))

    seed_xyz = np.array(
        [[0.00, 0.00, 0.00], [0.08, 0.01, 0.10], [0.16, 0.02, 0.20]],
        dtype=np.float64,
    )
    t = np.array([0.0, 1.0, 2.0], dtype=np.float64)

    trees: Dict[Tuple[int, int], Tuple[cKDTree, np.ndarray, np.ndarray]] = {}
    layer_surfaces: Dict[Tuple[int, int], dict] = {}
    layers: List[Tuple[int, int]] = []
    truth_points: List[np.ndarray] = []
    truth_hit_ids: List[int] = []

    next_hit_id = 1
    for i in range(spec.n_layers):
        layer = (8, i + 4)
        layers.append(layer)
        truth = np.array(
            [0.16 + 0.08 * (i + 1), 0.02 + 0.01 * (i + 1), 0.30 + 0.10 * i],
            dtype=np.float64,
        )
        truth_points.append(truth)

        pts = np.empty((n_cands, 3), dtype=np.float64)
        pts[0] = truth
        n_close = max(1, (n_cands - 1) // 2)
        if n_close > 0:
            pts[1 : 1 + n_close] = truth + rng.normal(scale=sigma, size=(n_close, 3))
        n_far = n_cands - 1 - n_close
        if n_far > 0:
            pts[1 + n_close :] = truth + rng.normal(scale=spec.clutter_sigma, size=(n_far, 3))

        ids = np.arange(next_hit_id, next_hit_id + n_cands, dtype=np.int64)
        next_hit_id += n_cands
        truth_hit_ids.append(int(ids[0]))

        trees[layer] = (cKDTree(pts), pts, ids)
        layer_surfaces[layer] = {
            "type": "disk",
            "n": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "p": np.array([0.0, 0.0, float(truth[2])], dtype=np.float64),
        }

    return BenchmarkEvent(
        spec=spec,
        trees=trees,
        layer_surfaces=layer_surfaces,
        layers=layers,
        seed_xyz=seed_xyz,
        t=t,
        truth_points=np.asarray(truth_points, dtype=np.float64),
        truth_hit_ids=np.asarray(truth_hit_ids, dtype=np.int64),
        noise_sigma=sigma,
    )


def _failed_result(method: str, runtime_s: float, error: Exception) -> TrackResult:
    return TrackResult(
        method=method,
        traj=np.empty((0, 3), dtype=np.float64),
        hit_ids=np.empty((0,), dtype=np.int64),
        score=float("inf"),
        runtime_s=float(runtime_s),
        status="failed",
        error=f"{type(error).__name__}: {error}",
    )


def _ok_result(
    method: str,
    traj: Sequence[Sequence[float]],
    hit_ids: Sequence[int],
    score: float,
    runtime_s: float,
) -> TrackResult:
    return TrackResult(
        method=method,
        traj=np.asarray(traj, dtype=np.float64),
        hit_ids=np.asarray(hit_ids, dtype=np.int64),
        score=float(score),
        runtime_s=float(runtime_s),
        status="ok",
        error="",
    )


def _run_random_baseline(event: BenchmarkEvent, seed: int) -> TrackResult:
    rng = np.random.default_rng(seed)
    start = perf_counter()
    traj = [event.seed_xyz[0], event.seed_xyz[1], event.seed_xyz[2]]
    hit_ids: List[int] = []
    score = 0.0
    for i, layer in enumerate(event.layers):
        pts = event.trees[layer][1]
        ids = event.trees[layer][2]
        idx = int(rng.integers(0, len(ids)))
        choice = pts[idx]
        traj.append(choice)
        hit_ids.append(int(ids[idx]))
        diff = choice - event.truth_points[i]
        score += float(np.dot(diff, diff))
    return _ok_result(
        "random_baseline", traj=traj, hit_ids=hit_ids, score=score, runtime_s=perf_counter() - start
    )


def _run_nearest_neighbor_baseline(event: BenchmarkEvent) -> TrackResult:
    start = perf_counter()
    traj = [event.seed_xyz[0], event.seed_xyz[1], event.seed_xyz[2]]
    hit_ids: List[int] = []
    score = 0.0
    for i, layer in enumerate(event.layers):
        prev = traj[-1]
        prev_prev = traj[-2]
        pred = prev + (prev - prev_prev)
        pts = event.trees[layer][1]
        ids = event.trees[layer][2]
        d2 = np.einsum("ij,ij->i", pts - pred, pts - pred, optimize=True)
        idx = int(np.argmin(d2))
        choice = pts[idx]
        traj.append(choice)
        hit_ids.append(int(ids[idx]))
        diff = choice - event.truth_points[i]
        score += float(np.dot(diff, diff))
    return _ok_result(
        "nearest_neighbor_baseline",
        traj=traj,
        hit_ids=hit_ids,
        score=score,
        runtime_s=perf_counter() - start,
    )


def _run_ekf_baseline(event: BenchmarkEvent, gate_multiplier: float | None = None) -> TrackResult:
    kwargs = dict(BRANCHER_RUN_KWARGS["ekf"])
    if gate_multiplier is not None:
        kwargs["gate_multiplier"] = float(gate_multiplier)
    return _run_brancher("ekf_baseline", "ekf", event, kwargs)


def _run_brancher(
    method_name: str,
    brancher_key: str,
    event: BenchmarkEvent,
    kwargs: Mapping[str, Any] | None = None,
) -> TrackResult:
    cls = BRANCHER_MAP[brancher_key]
    brancher_kwargs = dict(BRANCHER_RUN_KWARGS[brancher_key])
    if kwargs:
        brancher_kwargs.update(kwargs)

    start = perf_counter()
    try:
        brancher = cls(
            trees=event.trees,
            layer_surfaces=event.layer_surfaces,
            noise_std=event.noise_sigma,
            B_z=0.002,
            **brancher_kwargs,
        )
        if hasattr(brancher, "set_rng"):
            brancher.set_rng(event.spec.seed + 2026)
        branches, _ = brancher.run(event.seed_xyz, event.layers, event.t, plot_tree=False)
        if not branches:
            raise BrancherExecutionError("Brancher returned no candidate branches.")
        best = branches[0]
        return _ok_result(
            method_name,
            traj=best.get("traj", []),
            hit_ids=best.get("hit_ids", []),
            score=float(best.get("score", np.inf)),
            runtime_s=perf_counter() - start,
        )
    except RECOVERABLE_BRANCHER_EXCEPTIONS as exc:
        return _failed_result(method_name, perf_counter() - start, exc)
    except (RuntimeError, TypeError, KeyError, IndexError) as exc:
        return _failed_result(method_name, perf_counter() - start, exc)


def _in_expected_ranges(
    expected_ranges: Mapping[str, Mapping[str, float]],
    mse: float,
    recall: float,
    precision: float,
) -> bool:
    def _in_band(value: float, bounds: Mapping[str, float]) -> bool:
        return float(bounds["min"]) <= float(value) <= float(bounds["max"])

    return (
        _in_band(mse, expected_ranges["mse"])
        and _in_band(recall, expected_ranges["recall"])
        and _in_band(precision, expected_ranges["precision"])
    )


def _evaluate_result(event: BenchmarkEvent, result: TrackResult) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "benchmark": event.spec.name,
        "method": result.method,
        "status": result.status,
        "runtime_s": result.runtime_s,
        "score": result.score,
        "error": result.error,
    }
    if result.status != "ok":
        row.update(
            {
                "mse": np.nan,
                "recall": np.nan,
                "precision": np.nan,
                "f1": np.nan,
                "hit_recall_pct": 0.0,
                "length_ratio": 0.0,
                "within_expected": False,
            }
        )
        return row

    pred = result.traj[3:] if result.traj.shape[0] > 3 else np.empty((0, 3), dtype=np.float64)
    metrics = compute_metrics(
        pred,
        event.truth_points,
        tol=event.spec.tol,
        names=("mse", "recall", "precision", "f1"),
    )
    truth_set = set(int(v) for v in event.truth_hit_ids.tolist())
    pred_set = set(int(v) for v in result.hit_ids.tolist())
    hit_recall = 100.0 * (len(truth_set & pred_set) / max(1, len(truth_set)))
    length_ratio = float(pred.shape[0]) / float(max(1, event.truth_points.shape[0]))
    row.update(
        {
            "mse": float(metrics["mse"]),
            "recall": float(metrics["recall"]),
            "precision": float(metrics["precision"]),
            "f1": float(metrics["f1"]),
            "hit_recall_pct": hit_recall,
            "length_ratio": length_ratio,
        }
    )
    row["within_expected"] = _in_expected_ranges(
        event.spec.expected_ranges, row["mse"], row["recall"], row["precision"]
    )
    return row


def _build_scorecard(specs: Sequence[BenchmarkSpec], *, quick: bool) -> pd.DataFrame:
    methods = list(BASELINE_METHODS)
    methods.extend(QUICK_BRANCHERS if quick else FULL_BRANCHERS)
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        event = _build_event(spec)
        for method in methods:
            if method == "random_baseline":
                result = _run_random_baseline(event, seed=spec.seed + 99)
            elif method == "nearest_neighbor_baseline":
                result = _run_nearest_neighbor_baseline(event)
            elif method == "ekf_baseline":
                result = _run_ekf_baseline(event)
            else:
                result = _run_brancher(method, method, event)
            rows.append(_evaluate_result(event, result))
    return pd.DataFrame(rows)


def _run_sensitivity_sweep(spec: BenchmarkSpec, *, quick: bool) -> pd.DataFrame:
    if quick:
        noise_values = [spec.noise_sigma, spec.noise_sigma * 1.5]
        gate_values = [3.0]
        sparsity_values = [1.0, 0.6]
    else:
        noise_values = [spec.noise_sigma * 0.75, spec.noise_sigma, spec.noise_sigma * 1.5]
        gate_values = [2.0, 3.0, 5.0]
        sparsity_values = [1.0, 0.75, 0.5]

    rows: List[Dict[str, Any]] = []
    combo_seed = 0
    for noise in noise_values:
        for gate in gate_values:
            for sparsity in sparsity_values:
                combo_seed += 1
                event = _build_event(
                    spec,
                    noise_sigma=float(noise),
                    sparsity=float(sparsity),
                    seed_offset=combo_seed,
                )
                result = _run_ekf_baseline(event, gate_multiplier=gate)
                eval_row = _evaluate_result(event, result)
                eval_row.update(
                    {
                        "noise_sigma": float(noise),
                        "gate_multiplier": float(gate),
                        "layer_sparsity": float(sparsity),
                    }
                )
                eval_row["passed_sensitivity"] = (
                    eval_row["status"] == "ok"
                    and float(eval_row["recall"]) >= 30.0
                    and float(eval_row["mse"]) <= 0.08
                )
                rows.append(eval_row)
    return pd.DataFrame(rows)


def _run_numerical_stability_checks(spec: BenchmarkSpec) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    matrices = {
        "near_singular": np.array([[1.0, 0.0, 0.0], [0.0, 1e-12, 0.0], [0.0, 0.0, 1e-10]]),
        "rank_deficient": np.array([[1.0, 0.9, 0.9], [0.9, 0.81, 0.81], [0.9, 0.81, 0.81]]),
        "indefinite": np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 2.0], [3.0, 2.0, 1.0]]),
    }
    diff = np.array([[0.01, -0.02, 0.03], [0.02, 0.01, -0.01]], dtype=np.float64)
    H = np.zeros((3, 7), dtype=np.float64)
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0
    P_pred = np.eye(7, dtype=np.float64)

    for name, S in matrices.items():
        ok = True
        err = ""
        min_eig = np.nan
        try:
            L = factor_S(S)
            chi = chi2_batch(diff, S)
            K = kalman_gain(P_pred, H, S)
            min_eig = _safe_min_1d(np.linalg.eigvalsh(L @ L.T))
            ok = bool(
                np.all(np.isfinite(L)) and np.all(np.isfinite(chi)) and np.all(np.isfinite(K))
            )
        except RECOVERABLE_BRANCHER_EXCEPTIONS as exc:
            ok = False
            err = f"{type(exc).__name__}: {exc}"

        rows.append(
            {
                "check": name,
                "passed": ok,
                "min_reconstructed_eig": float(min_eig) if np.isfinite(min_eig) else np.nan,
                "error": err,
            }
        )

    low_noise_event = _build_event(spec, noise_sigma=1e-4, sparsity=0.8, seed_offset=500)
    low_noise_res = _run_ekf_baseline(low_noise_event, gate_multiplier=12.0)
    rows.append(
        {
            "check": "low_noise_brancher_run",
            "passed": low_noise_res.status == "ok" and low_noise_res.hit_ids.size > 0,
            "min_reconstructed_eig": np.nan,
            "error": low_noise_res.error,
        }
    )

    return pd.DataFrame(rows)


def _collect_covariances_for_calibration(event: BenchmarkEvent) -> List[np.ndarray]:
    brancher = HelixEKFBrancher(
        trees=event.trees,
        layer_surfaces=event.layer_surfaces,
        noise_std=event.noise_sigma,
        B_z=0.002,
        **BRANCHER_RUN_KWARGS["ekf"],
    )
    brancher.set_rng(event.spec.seed + 77)
    state_dim = 7
    dt0 = float((event.t[1] - event.t[0]) if event.t.size >= 2 else 1.0)
    v0, k0 = brancher._estimate_seed_helix(event.seed_xyz, dt0, brancher.B_z)
    state = np.hstack([event.seed_xyz[2], v0.astype(np.float64), np.array([k0], dtype=np.float64)])
    cov = np.eye(state_dim, dtype=np.float64) * 0.1
    covs: List[np.ndarray] = []
    for i, layer in enumerate(event.layers):
        try:
            dt = brancher._solve_dt_to_surface(state, event.layer_surfaces[layer], dt_init=dt0)
        except RECOVERABLE_BRANCHER_EXCEPTIONS:
            continue
        x_pred, P_pred, S, H = brancher._ekf_predict(state, cov, float(dt))
        covs.append(np.asarray(S, dtype=np.float64))
        state, cov = brancher._ekf_update_meas(x_pred, P_pred, event.truth_points[i], H, S)
    return covs


def _run_uncertainty_calibration(spec: BenchmarkSpec, *, quick: bool) -> pd.DataFrame:
    event = _build_event(spec, seed_offset=900)
    covariances = _collect_covariances_for_calibration(event)
    if not covariances:
        return pd.DataFrame(
            [
                {
                    "quantile": np.nan,
                    "expected_acceptance": np.nan,
                    "empirical_acceptance": np.nan,
                    "abs_error": np.nan,
                    "passed": False,
                    "error": "No innovation covariances available.",
                }
            ]
        )

    quantiles = [0.5, 0.8, 0.95] if quick else [0.5, 0.8, 0.95, 0.99]
    n_samples = 800 if quick else 3000
    rng = np.random.default_rng(spec.seed + 3001)
    rows: List[Dict[str, Any]] = []

    for q in quantiles:
        empirical_values: List[float] = []
        threshold = float(chi2_dist.ppf(q, df=3))
        for S in covariances:
            samples = rng.multivariate_normal(mean=np.zeros(3), cov=S, size=n_samples)
            values = chi2_batch(samples, S)
            empirical_values.append(float(np.mean(values <= threshold)))
        empirical = float(np.mean(empirical_values))
        abs_error = abs(empirical - float(q))
        rows.append(
            {
                "quantile": float(q),
                "expected_acceptance": float(q),
                "empirical_acceptance": empirical,
                "abs_error": abs_error,
                "passed": abs_error <= 0.035,
                "error": "",
            }
        )
    return pd.DataFrame(rows)


def _spd3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    return A @ A.T + np.eye(3) * 1e-2


def _run_kernel_consistency_checks(*, quick: bool) -> pd.DataFrame:
    trials = 6 if quick else 20
    max_chi2_abs = 0.0
    max_gain_abs = 0.0
    for i in range(trials):
        rng = np.random.default_rng(100 + i)
        diff = rng.normal(size=(24, 3)).astype(np.float64)
        S = _spd3(1000 + i)
        P_pred = rng.normal(size=(7, 7)).astype(np.float64)
        P_pred = P_pred @ P_pred.T + np.eye(7) * 1e-2
        H = np.zeros((3, 7), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0

        chi_public = chi2_batch(diff, S)
        chi_numpy = _chi2_batch_numpy(diff, S)
        gain_public = kalman_gain(P_pred, H, S)
        gain_numpy = _kalman_gain_numpy(P_pred, H, S)
        max_chi2_abs = max(max_chi2_abs, float(np.max(np.abs(chi_public - chi_numpy))))
        max_gain_abs = max(max_gain_abs, float(np.max(np.abs(gain_public - gain_numpy))))

    passed = max_chi2_abs <= 1e-8 and max_gain_abs <= 1e-8
    return pd.DataFrame(
        [
            {
                "trials": trials,
                "numba_enabled": bool(NUMBA_OK),
                "max_abs_diff_chi2": max_chi2_abs,
                "max_abs_diff_gain": max_gain_abs,
                "passed": passed,
            }
        ]
    )


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    header_row = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join([header_row, separator, *body])


def _write_summary_markdown(
    path: Path,
    scorecard: pd.DataFrame,
    sensitivity: pd.DataFrame,
    stability: pd.DataFrame,
    calibration: pd.DataFrame,
    consistency: pd.DataFrame,
) -> None:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    score_rows: List[Dict[str, Any]] = list(scorecard.to_dict(orient="records"))
    sensitivity_rows: List[Dict[str, Any]] = list(sensitivity.to_dict(orient="records"))
    stability_rows: List[Dict[str, Any]] = list(stability.to_dict(orient="records"))
    calibration_rows: List[Dict[str, Any]] = list(calibration.to_dict(orient="records"))
    consistency_rows: List[Dict[str, Any]] = list(consistency.to_dict(orient="records"))

    brancher_set = set(FULL_BRANCHERS + QUICK_BRANCHERS)
    brancher_ok = [row for row in score_rows if row["method"] in brancher_set and row["status"] == "ok"]
    by_method: Dict[str, Dict[str, float]] = {}
    for row in brancher_ok:
        method = str(row["method"])
        entry = by_method.setdefault(
            method,
            {"mse": 0.0, "recall": 0.0, "precision": 0.0, "runtime_s": 0.0, "count": 0.0},
        )
        entry["mse"] += float(row["mse"])
        entry["recall"] += float(row["recall"])
        entry["precision"] += float(row["precision"])
        entry["runtime_s"] += float(row["runtime_s"])
        entry["count"] += 1.0

    agg_rows: List[List[str]] = []
    for method, vals in by_method.items():
        count = max(1.0, vals["count"])
        agg_rows.append(
            [
                method,
                f"{vals['mse'] / count:.6f}",
                f"{vals['recall'] / count:.2f}",
                f"{vals['precision'] / count:.2f}",
                f"{vals['runtime_s'] / count:.4f}",
            ]
        )
    agg_rows.sort(key=lambda row: float(row[1]))

    base_rows = []
    for row in score_rows:
        if row["method"] not in BASELINE_METHODS:
            continue
        base_rows.append(
            [
                str(row["benchmark"]),
                str(row["method"]),
                str(row["status"]),
                f"{float(row['mse']):.6f}" if np.isfinite(row["mse"]) else "nan",
                f"{float(row['recall']):.2f}" if np.isfinite(row["recall"]) else "nan",
                f"{float(row['precision']):.2f}" if np.isfinite(row["precision"]) else "nan",
            ]
        )

    sens_pass = sum(bool(row.get("passed_sensitivity", False)) for row in sensitivity_rows)
    sens_total = len(sensitivity_rows)
    stab_pass = sum(bool(row.get("passed", False)) for row in stability_rows)
    stab_total = len(stability_rows)
    cal_pass = sum(bool(row.get("passed", False)) for row in calibration_rows)
    cal_total = len(calibration_rows)
    con_pass = bool(consistency_rows[0]["passed"]) if consistency_rows else False
    if score_rows:
        expected_rate = (
            sum(bool(row.get("within_expected", False)) for row in score_rows) / float(len(score_rows))
        )
    else:
        expected_rate = 0.0

    lines = [
        "# LP4 Validation Summary",
        "",
        f"- Generated: `{generated}`",
        f"- Scorecard rows: `{len(scorecard)}`",
        f"- Expected-range hit rate: `{expected_rate * 100.0:.1f}%`",
        f"- Sensitivity pass count: `{sens_pass}/{sens_total}`",
        f"- Stability pass count: `{stab_pass}/{stab_total}`",
        f"- Calibration pass count: `{cal_pass}/{cal_total}`",
        f"- NumPy/Numba consistency: `{'pass' if con_pass else 'fail'}`",
        "",
        "## Brancher Scorecards",
        "",
    ]
    if agg_rows:
        lines.append(
            _markdown_table(
                ["method", "mean_mse", "mean_recall", "mean_precision", "mean_runtime_s"],
                agg_rows,
            )
        )
    else:
        lines.append("_No successful brancher runs._")

    lines.extend(["", "## Baseline Comparators", ""])
    lines.append(
        _markdown_table(
            ["benchmark", "method", "status", "mse", "recall", "precision"],
            base_rows,
        )
    )

    lines.extend(["", "## Sensitivity Sweep", ""])
    sens_rows = []
    for row in sensitivity_rows[:10]:
        sens_rows.append(
            [
                f"{float(row['noise_sigma']):.4f}",
                f"{float(row['gate_multiplier']):.2f}",
                f"{float(row['layer_sparsity']):.2f}",
                f"{float(row['mse']):.6f}" if np.isfinite(row["mse"]) else "nan",
                f"{float(row['recall']):.2f}" if np.isfinite(row["recall"]) else "nan",
                str(bool(row["passed_sensitivity"])),
            ]
        )
    lines.append(
        _markdown_table(
            ["noise_sigma", "gate_multiplier", "layer_sparsity", "mse", "recall", "pass"],
            sens_rows,
        )
    )

    lines.extend(["", "## Numerical Stability", ""])
    stab_rows = [[row["check"], str(bool(row["passed"])), row.get("error") or ""] for row in stability_rows]
    lines.append(_markdown_table(["check", "passed", "error"], stab_rows))

    lines.extend(["", "## Uncertainty Calibration", ""])
    cal_rows = []
    for row in calibration_rows:
        cal_rows.append(
            [
                f"{float(row['quantile']):.2f}" if np.isfinite(row["quantile"]) else "nan",
                f"{float(row['expected_acceptance']):.3f}"
                if np.isfinite(row["expected_acceptance"])
                else "nan",
                f"{float(row['empirical_acceptance']):.3f}"
                if np.isfinite(row["empirical_acceptance"])
                else "nan",
                f"{float(row['abs_error']):.4f}" if np.isfinite(row["abs_error"]) else "nan",
                str(bool(row["passed"])),
            ]
        )
    lines.append(
        _markdown_table(
            ["q", "expected", "empirical", "abs_error", "passed"],
            cal_rows,
        )
    )

    lines.extend(["", "## NumPy vs Numba Consistency", ""])
    if not consistency_rows:
        lines.append("_No consistency rows generated._")
    else:
        c_row: Dict[str, Any] = dict(consistency_rows[0])
        lines.append(
            _markdown_table(
                ["trials", "numba_enabled", "max_abs_diff_chi2", "max_abs_diff_gain", "passed"],
                [
                    [
                        int(c_row["trials"]),
                        str(bool(c_row["numba_enabled"])),
                        f"{float(c_row['max_abs_diff_chi2']):.3e}",
                        f"{float(c_row['max_abs_diff_gain']):.3e}",
                        str(bool(c_row["passed"])),
                    ]
                ],
            )
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_validation(
    *,
    benchmarks_path: Path = BENCHMARKS_FILE,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    quick: bool = False,
    strict: bool = False,
) -> Dict[str, Any]:
    _patch_numpy_reduction_initials()
    specs, sensitivity_name = _load_benchmark_specs(benchmarks_path)
    if quick:
        specs = specs[:2]
    spec_by_name = {spec.name: spec for spec in specs}
    sensitivity_spec = spec_by_name.get(sensitivity_name, specs[0])

    scorecard = _build_scorecard(specs, quick=quick)
    sensitivity = _run_sensitivity_sweep(sensitivity_spec, quick=quick)
    stability = _run_numerical_stability_checks(sensitivity_spec)
    calibration = _run_uncertainty_calibration(sensitivity_spec, quick=quick)
    consistency = _run_kernel_consistency_checks(quick=quick)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    scorecard.to_csv(artifacts_dir / "scorecard.csv", index=False)
    sensitivity.to_csv(artifacts_dir / "sensitivity.csv", index=False)
    stability.to_csv(artifacts_dir / "stability.csv", index=False)
    calibration.to_csv(artifacts_dir / "calibration.csv", index=False)
    consistency.to_csv(artifacts_dir / "kernel_consistency.csv", index=False)
    _write_summary_markdown(
        artifacts_dir / "summary.md",
        scorecard=scorecard,
        sensitivity=sensitivity,
        stability=stability,
        calibration=calibration,
        consistency=consistency,
    )

    score_rows: List[Dict[str, Any]] = list(scorecard.to_dict(orient="records"))
    stability_rows: List[Dict[str, Any]] = list(stability.to_dict(orient="records"))
    calibration_rows: List[Dict[str, Any]] = list(calibration.to_dict(orient="records"))
    consistency_rows: List[Dict[str, Any]] = list(consistency.to_dict(orient="records"))

    brancher_set = set(FULL_BRANCHERS + QUICK_BRANCHERS)
    brancher_subset = [row for row in score_rows if row["method"] in brancher_set]
    branchers_ok = bool(brancher_subset) and all(row["status"] == "ok" for row in brancher_subset)
    stability_ok = bool(stability_rows) and all(bool(row["passed"]) for row in stability_rows)
    calibration_ok = bool(calibration_rows) and all(bool(row["passed"]) for row in calibration_rows)
    consistency_ok = bool(consistency_rows) and bool(consistency_rows[0]["passed"])
    overall_pass = branchers_ok and stability_ok and calibration_ok and consistency_ok

    output = {
        "scorecard": scorecard,
        "sensitivity": sensitivity,
        "stability": stability,
        "calibration": calibration,
        "kernel_consistency": consistency,
        "overall_pass": overall_pass,
        "artifacts_dir": artifacts_dir,
    }
    if strict and not overall_pass:
        raise SystemExit(2)
    return output


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run LP4 validation suite and write artifacts.")
    p.add_argument(
        "--benchmarks",
        type=Path,
        default=BENCHMARKS_FILE,
        help="Path to validation benchmark specification JSON.",
    )
    p.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory for CSV/Markdown validation artifacts.",
    )
    p.add_argument("--quick", action="store_true", help="Run reduced-size validation for smoke checks.")
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when overall validation status fails.",
    )
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    out = run_validation(
        benchmarks_path=args.benchmarks,
        artifacts_dir=args.artifacts_dir,
        quick=bool(args.quick),
        strict=bool(args.strict),
    )
    scorecard = out["scorecard"]
    ok_rows = int(np.sum(scorecard["status"] == "ok"))
    total_rows = int(len(scorecard))
    print(f"Validation complete: {ok_rows}/{total_rows} successful method runs.")
    print(f"Overall status: {'PASS' if out['overall_pass'] else 'FAIL'}")
    print(f"Artifacts: {out['artifacts_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
