from __future__ import annotations

from typing import Any, Dict, Type

import networkx as nx
import pytest

from trackml_reco.branchers.aco import HelixEKFACOBrancher
from trackml_reco.branchers.astar import HelixEKFAStarBrancher
from trackml_reco.branchers.ekf import HelixEKFBrancher
from trackml_reco.branchers.ga import HelixEKFGABrancher
from trackml_reco.branchers.hungarian import HelixEKFHungarianBrancher
from trackml_reco.branchers.pso import HelixEKFPSOBrancher
from trackml_reco.branchers.sa import HelixEKFSABrancher
from tests.fixtures.synthetic_event import BrancherFixture


@pytest.mark.integration
@pytest.mark.parametrize(
    "brancher_cls, kwargs",
    [
        (
            HelixEKFBrancher,
            {
                "num_branches": 4,
                "survive_top": 2,
                "max_cands": 8,
                "step_candidates": 3,
                "gate_multiplier": 10.0,
            },
        ),
        (
            HelixEKFAStarBrancher,
            {
                "max_cands": 8,
                "step_candidates": 3,
                "beam_width": 3,
                "gate_multiplier": 10.0,
                "angle_weight": 0.0,
                "curvature_weight": 0.0,
                "trend_weight": 0.0,
                "perp_weight": 0.0,
                "flip_weight": 0.0,
            },
        ),
        (
            HelixEKFACOBrancher,
            {
                "n_ants": 4,
                "n_iters": 1,
                "max_cands": 8,
                "step_candidates": 3,
                "gate_multiplier": 10.0,
                "alpha": 1.0,
                "beta": 1.0,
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
            {
                "pop_size": 8,
                "n_gens": 3,
                "max_cands": 8,
                "step_candidates": 3,
                "patience": 1,
            },
        ),
        (
            HelixEKFHungarianBrancher,
            {
                "max_cands": 8,
                "beam_size": 2,
                "step_candidates": 3,
                "gate_multiplier": 10.0,
            },
        ),
    ],
)
def test_branchers_run_on_shared_fixture(
    brancher_fixture: BrancherFixture,
    brancher_cls: Type,
    kwargs: Dict[str, Any],
) -> None:
    br = brancher_cls(
        trees=brancher_fixture.trees,
        layer_surfaces=brancher_fixture.layer_surfaces,
        noise_std=0.1,
        B_z=0.002,
        **kwargs,
    )
    if hasattr(br, "set_rng"):
        br.set_rng(123)

    branches, graph = br.run(
        brancher_fixture.seed_xyz,
        brancher_fixture.layers,
        brancher_fixture.t,
        plot_tree=False,
    )

    assert graph is None or isinstance(graph, nx.DiGraph)
    assert isinstance(branches, list)
    assert len(branches) >= 1

    top = branches[0]
    for key in ("traj", "hit_ids", "state", "cov", "score"):
        assert key in top
    assert len(top["traj"]) >= 3
    assert isinstance(top["score"], float)
