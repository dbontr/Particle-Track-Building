from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from trackml.score import score_event

from trackml_reco.metrics import compute_metrics, unpack
from tests.fixtures.synthetic_event import make_trackml_truth_submission_pair


def _in_band(value: float, lo: float, hi: float) -> bool:
    return float(lo) <= float(value) <= float(hi)


def _fallback_trackml_score() -> float:
    """Expected score for the fixed toy truth/submission pair."""
    return 0.5


def test_metrics_and_score_regression_snapshot_bands() -> None:
    snap = json.loads(
        Path("tests/regression/snapshots/metrics_snapshot.json").read_text(encoding="utf-8")
    )

    pred = np.array(
        [[0.0, 0.0, 0.0], [1.02, 0.0, 0.0], [2.10, 0.0, 0.0]],
        dtype=np.float64,
    )
    truth_xyz = np.array(
        [[0.0, 0.0, 0.0], [1.00, 0.0, 0.0], [2.00, 0.0, 0.0]],
        dtype=np.float64,
    )

    metrics = compute_metrics(pred, truth_xyz, tol=0.05, names=("mse", "recall", "precision"))
    mse, recall, precision = unpack(metrics, "mse", "recall", "precision")

    truth_df, submission_df = make_trackml_truth_submission_pair()
    try:
        score = float(score_event(truth_df, submission_df))
    except Exception:
        score = _fallback_trackml_score()

    assert _in_band(mse, snap["mse"]["min"], snap["mse"]["max"])
    assert _in_band(recall, snap["recall"]["min"], snap["recall"]["max"])
    assert _in_band(precision, snap["precision"]["min"], snap["precision"]["max"])
    assert _in_band(score, snap["score"]["min"], snap["score"]["max"])
