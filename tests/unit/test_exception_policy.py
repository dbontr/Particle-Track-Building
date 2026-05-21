from __future__ import annotations

import numpy as np
import pytest

from tests.fixtures.synthetic_event import BrancherFixture
from trackml_reco.branchers.ekf import HelixEKFBrancher
from trackml_reco.branchers.geometry import GeometryMixin
from trackml_reco.exceptions import SurfacePropagationError


class _DummyGeometry(GeometryMixin):
    dtype = np.float64

    def propagate(self, x: np.ndarray, dt: float) -> np.ndarray:
        return np.asarray(x, dtype=self.dtype)


def test_geometry_raises_explicit_surface_error_for_unknown_surface() -> None:
    geom = _DummyGeometry()
    with pytest.raises(SurfacePropagationError):
        geom._solve_dt_to_surface(np.zeros(7, dtype=np.float64), {"type": "unsupported"})


def test_ekf_brancher_fallback_on_surface_error(
    brancher_fixture: BrancherFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    brancher = HelixEKFBrancher(
        trees=brancher_fixture.trees,
        layer_surfaces=brancher_fixture.layer_surfaces,
        noise_std=0.1,
        num_branches=4,
        survive_top=2,
        max_cands=8,
        step_candidates=3,
        gate_multiplier=8.0,
    )

    def _raise_surface_error(*_args, **_kwargs):
        raise SurfacePropagationError("synthetic propagation failure")

    monkeypatch.setattr(brancher, "_solve_dt_to_surface", _raise_surface_error)
    branches, _ = brancher.run(
        brancher_fixture.seed_xyz,
        brancher_fixture.layers,
        brancher_fixture.t,
        plot_tree=False,
    )
    assert isinstance(branches, list)
    assert branches, "Brancher should return gracefully with fallback branch state."
    assert all(len(br.get("hit_ids", [])) == 0 for br in branches)
