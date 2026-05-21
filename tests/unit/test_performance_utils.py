from __future__ import annotations

import numpy as np

from trackml_reco.ekf_kernels import ensure_numba_warmup
from trackml_reco.parallel_track_builder import SharedHitBook


def test_numba_warmup_returns_expected_fields() -> None:
    stats = ensure_numba_warmup()
    for key in ("numba_enabled", "cold_call_s", "warm_call_s", "warmup_speedup"):
        assert key in stats
        assert np.isfinite(float(stats[key]))


def test_shared_hit_book_reports_contention_stats() -> None:
    book = SharedHitBook()

    assert book.try_claim_branch([1, 2, 3], branch_score=1.0, margin=0.1, owner_track_id=10)
    assert not book.try_claim_branch([2, 4], branch_score=2.0, margin=0.1, owner_track_id=11)

    stats = book.stats()
    assert stats["attempts"] >= 2
    assert stats["claims_ok"] >= 1
    assert stats["claims_rejected"] >= 1
    assert stats["owned_hits"] >= 3
