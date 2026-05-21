from __future__ import annotations

import re
from pathlib import Path
from typing import List


def _natural_key(path: Path):
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def resolve_event_paths(file_arg: str, n_events: int) -> List[Path]:
    """Resolve --file into concrete .zip event paths with deterministic ordering."""
    n = max(1, int(n_events))
    p = Path(file_arg)

    if any(ch in file_arg for ch in "*?[]"):
        matches = sorted([Path(x) for x in p.parent.glob(p.name)], key=_natural_key)
        return matches[:n]

    if p.is_dir():
        matches = sorted(p.glob("*.zip"), key=_natural_key)
        return matches[:n]

    if p.suffix.lower() == ".zip" and p.exists() and n > 1:
        sibs = sorted(p.parent.glob("*.zip"), key=_natural_key)
        if p in sibs:
            i = sibs.index(p)
            return sibs[i : i + n]
        return [p]

    return [p]


__all__ = ["resolve_event_paths"]
