from __future__ import annotations

import numpy as np

from trackml_reco.branchers.template_brancher import HelixEKFTemplateBrancher
from tests.fixtures.synthetic_event import BrancherFixture


def _make_brancher(fx: BrancherFixture) -> HelixEKFTemplateBrancher:
    return HelixEKFTemplateBrancher(
        trees=fx.trees,
        layer_surfaces=fx.layer_surfaces,
        noise_std=0.1,
        max_cands=8,
        step_candidates=4,
        gate_multiplier=10.0,
        gate_tighten=0.10,
    )


def test_base_contract_shapes(brancher_fixture: BrancherFixture) -> None:
    br = _make_brancher(brancher_fixture)

    H = br.H_jac(np.zeros(7, dtype=np.float64))
    assert H.shape == (3, 7)

    x0 = np.array([0.2, 0.0, 0.2, 0.07, 0.01, 0.1, 0.01], dtype=np.float64)
    P0 = np.eye(7, dtype=np.float64) * 0.1

    x_pred, P_pred, S = br.ekf_predict(x0, P0, dt=0.5)
    assert x_pred.shape == (7,)
    assert P_pred.shape == (7, 7)
    assert S.shape == (3, 3)
    assert np.all(np.diag(S) > 0)


def test_gate_radius_tightens_with_depth(brancher_fixture: BrancherFixture) -> None:
    br = _make_brancher(brancher_fixture)
    S = np.eye(3, dtype=np.float64) * 0.25

    r0 = br._gate_radius_trace(S, depth_frac=0.0)
    r1 = br._gate_radius_trace(S, depth_frac=1.0)
    assert r1 <= r0


def test_topk_candidates_are_sorted_and_bounded(brancher_fixture: BrancherFixture) -> None:
    br = _make_brancher(brancher_fixture)

    layer = brancher_fixture.layers[0]
    x_pred = np.array([0.24, 0.03, 0.30, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    S = np.eye(3, dtype=np.float64) * 0.05

    pts, ids, chi2 = br._layer_topk_candidates(x_pred, S, layer, k=3, depth_frac=0.1)
    assert pts.shape[0] <= 3
    assert ids.shape[0] == pts.shape[0] == chi2.shape[0]
    assert np.all(np.diff(chi2) >= 0.0)


def test_deny_semantics_hard_vs_penalize(brancher_fixture: BrancherFixture) -> None:
    br = _make_brancher(brancher_fixture)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=np.float64)
    ids = np.array([11, 12, 13], dtype=np.int64)
    costs = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    br.set_deny_hits([12], mode="hard")
    _, ids_hard, costs_hard = br._apply_deny(pts, ids, costs)
    assert 12 not in set(ids_hard.tolist())
    assert costs_hard.shape[0] == 2

    br.set_deny_hits([12], mode="penalize", penalty=5.0)
    _, ids_pen, costs_pen = br._apply_deny(pts, ids, costs)
    idx = int(np.where(ids_pen == 12)[0][0])
    assert np.isclose(costs_pen[idx], 6.0)
