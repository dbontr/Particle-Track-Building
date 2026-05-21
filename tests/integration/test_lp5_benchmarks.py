from __future__ import annotations

from pathlib import Path

import pytest

from bench.run import run_benchmarks


@pytest.mark.integration
@pytest.mark.benchmark
def test_lp5_benchmark_quick_writes_artifacts(tmp_path: Path) -> None:
    out = run_benchmarks(quick=True, strict=False, artifacts_dir=tmp_path)

    assert "overall_pass" in out
    assert not out["micro"].empty
    assert not out["branchers"].empty
    assert not out["records"].empty

    expected_files = [
        "benchmark_results.csv",
        "benchmark_micro.csv",
        "benchmark_branchers.csv",
        "benchmark_summary.md",
        "benchmark_results.json",
    ]
    for name in expected_files:
        assert (tmp_path / name).exists(), f"Missing benchmark artifact: {name}"


@pytest.mark.benchmark
def test_lp5_benchmark_thresholds_strict(tmp_path: Path) -> None:
    out = run_benchmarks(quick=True, strict=True, artifacts_dir=tmp_path)
    assert out["overall_pass"] is True
