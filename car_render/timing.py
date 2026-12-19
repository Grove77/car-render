"""Per-stage timing so the slow part of a frame is always visible."""
from __future__ import annotations

import time
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from typing import Dict


class StageTimer:
    """Records the last and the smoothed duration of named stages, in milliseconds."""

    def __init__(self, smoothing: float = 0.9):
        self.smoothing = smoothing
        self.last = OrderedDict()   # type: Dict[str, float]
        self.mean = OrderedDict()   # type: Dict[str, float]
        self.total = defaultdict(float)
        self.count = defaultdict(int)

    def add(self, name: str, ms: float) -> None:
        self.last[name] = ms
        previous = self.mean.get(name)
        self.mean[name] = ms if previous is None else self.smoothing * previous + (1 - self.smoothing) * ms
        self.total[name] += ms
        self.count[name] += 1

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter() - start) * 1000.0)

    def smoothed(self) -> Dict[str, float]:
        return {k: round(v, 1) for k, v in self.mean.items()}

    def averages(self) -> Dict[str, float]:
        return {k: round(self.total[k] / self.count[k], 1) for k in self.total}
