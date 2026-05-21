from __future__ import annotations

import time

import pytest

from trackml_reco.branchers.ekf import HelixEKFBrancher
from tests.fixtures.synthetic_event import BrancherFixture


@pytest.mark.benchmark
def test_tiny_fixture_runtime_budget(brancher_fixture: BrancherFixture) -> None:
    br = HelixEKFBrancher(
        trees=brancher_fixture.trees,
        layer_surfaces=brancher_fixture.layer_surfaces,
        noise_std=0.1,
        num_branches=4,
        survive_top=2,
        max_cands=8,
        step_candidates=3,
        gate_multiplier=10.0,
    )

    # Warmup avoids counting first-run kernel/JIT setup in runtime budget.
    br.run(brancher_fixture.seed_xyz, brancher_fixture.layers, brancher_fixture.t)

    t0 = time.perf_counter()
    branches, _ = br.run(brancher_fixture.seed_xyz, brancher_fixture.layers, brancher_fixture.t)
    dt = time.perf_counter() - t0

    assert branches
    assert dt < 3.0
