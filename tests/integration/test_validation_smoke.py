from __future__ import annotations

from pathlib import Path

import pytest

from validation.run import run_validation


@pytest.mark.integration
def test_validation_quick_generates_artifacts(tmp_path: Path) -> None:
    out = run_validation(artifacts_dir=tmp_path, quick=True, strict=False)

    assert "overall_pass" in out
    assert not out["scorecard"].empty
    assert not out["sensitivity"].empty
    assert not out["stability"].empty
    assert not out["calibration"].empty
    assert not out["kernel_consistency"].empty

    expected_files = [
        "scorecard.csv",
        "sensitivity.csv",
        "stability.csv",
        "calibration.csv",
        "kernel_consistency.csv",
        "summary.md",
    ]
    for name in expected_files:
        assert (tmp_path / name).exists(), f"Missing validation artifact: {name}"
