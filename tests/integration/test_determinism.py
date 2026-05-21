from __future__ import annotations

from typing import Any, Dict, Type

import pytest

from trackml_reco.branchers.aco import HelixEKFACOBrancher
from trackml_reco.branchers.ga import HelixEKFGABrancher
from trackml_reco.branchers.pso import HelixEKFPSOBrancher
from trackml_reco.branchers.sa import HelixEKFSABrancher
from tests.fixtures.synthetic_event import BrancherFixture


def _run_signature(brancher: Any, fx: BrancherFixture) -> tuple[tuple[int, ...], float]:
    branches, _ = brancher.run(fx.seed_xyz, fx.layers, fx.t, plot_tree=False)
    assert branches, "Brancher produced no branches in determinism test"
    first = branches[0]
    hit_ids = tuple(int(h) for h in first["hit_ids"])
    score = round(float(first["score"]), 10)
    return hit_ids, score


@pytest.mark.integration
@pytest.mark.parametrize(
    "brancher_cls, kwargs",
    [
        (
            HelixEKFACOBrancher,
            {
                "n_ants": 4,
                "n_iters": 1,
                "max_cands": 8,
                "step_candidates": 3,
                "gate_multiplier": 10.0,
            },
        ),
        (
            HelixEKFPSOBrancher,
            {
                "n_particles": 4,
                "n_iters": 2,
                "max_cands": 8,
                "step_candidates": 3,
                "gate_multiplier": 10.0,
                "patience": 1,
            },
        ),
        (
            HelixEKFSABrancher,
            {
                "n_iters": 30,
                "max_cands": 8,
                "step_candidates": 3,
                "gate_multiplier": 10.0,
                "max_no_improve": 5,
                "time_budget_s": 0.25,
            },
        ),
        (
            HelixEKFGABrancher,
            {"pop_size": 8, "n_gens": 3, "max_cands": 8, "step_candidates": 3, "patience": 1},
        ),
    ],
)
def test_same_seed_same_output(
    brancher_fixture: BrancherFixture,
    brancher_cls: Type,
    kwargs: Dict[str, Any],
) -> None:
    b1 = brancher_cls(
        trees=brancher_fixture.trees,
        layer_surfaces=brancher_fixture.layer_surfaces,
        noise_std=0.1,
        B_z=0.002,
        **kwargs,
    )
    b2 = brancher_cls(
        trees=brancher_fixture.trees,
        layer_surfaces=brancher_fixture.layer_surfaces,
        noise_std=0.1,
        B_z=0.002,
        **kwargs,
    )

    if hasattr(b1, "set_rng"):
        b1.set_rng(2026)
    if hasattr(b2, "set_rng"):
        b2.set_rng(2026)

    assert _run_signature(b1, brancher_fixture) == _run_signature(b2, brancher_fixture)
