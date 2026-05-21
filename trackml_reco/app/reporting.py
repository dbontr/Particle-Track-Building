from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class EventSummary:
    event_name: str
    score: float
    avg_mse: float | None
    avg_pct_hits: float | None


@dataclass
class RunSummary:
    events: List[EventSummary]

    @property
    def mean_score(self) -> float:
        return float(np.mean([e.score for e in self.events])) if self.events else float("nan")

    @property
    def mean_event_mse(self) -> float | None:
        vals = [e.avg_mse for e in self.events if e.avg_mse is not None]
        return float(np.mean(vals)) if vals else None

    @property
    def mean_event_pct_hits(self) -> float | None:
        vals = [e.avg_pct_hits for e in self.events if e.avg_pct_hits is not None]
        return float(np.mean(vals)) if vals else None
