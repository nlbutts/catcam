"""Cat counting: smoothed count of cats in view with change detection.

Per-frame detection counts are noisy — single-frame dropouts and cats sitting
near the confidence boundary make the raw count flicker. This module keeps a
sliding window of samples and uses the median as the reported count. When the
median moves to a new value and *stays* there for ``stable_sec``, a
:class:`CountEvent` is emitted. That way every genuine change (including a
decrease to zero — "the cat left") notifies, while flicker never does.
"""

from __future__ import annotations

import logging
import math
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class CountEvent:
    """The smoothed cat count moved away from the last reported value."""

    previous: int
    current: int
    timestamp: float

    @property
    def delta(self) -> int:
        return self.current - self.previous

    @property
    def is_decrease(self) -> bool:
        return self.current < self.previous

    @property
    def all_left(self) -> bool:
        return self.current == 0 and self.previous > 0


class CatCounter:
    """Tracks how many cats are in view.

    Parameters
    ----------
    window_sec:
        Length of the sliding sample window used for the median.
    stable_sec:
        A new median value must persist this long before an event fires.
    """

    def __init__(self, window_sec: float = 3.0, stable_sec: float = 2.0) -> None:
        self._window_sec = max(float(window_sec), 0.5)
        self._stable_sec = max(float(stable_sec), 0.0)
        self._samples: deque[tuple[float, int]] = deque()
        self._reported: Optional[int] = None
        self._pending: Optional[tuple[int, float]] = None  # (target, since_ts)
        self._lock = threading.Lock()

    @property
    def count(self) -> Optional[int]:
        """Last reported (smoothed) count, or None before the first sample."""
        with self._lock:
            return self._reported

    def update(
        self, raw_count: int, timestamp: Optional[float] = None
    ) -> Optional[CountEvent]:
        """Feed one frame's detection count; returns a CountEvent when the
        smoothed count changed and stayed changed."""
        ts = time.time() if timestamp is None else float(timestamp)
        with self._lock:
            self._samples.append((ts, int(raw_count)))
            cutoff = ts - self._window_sec
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()

            median = statistics.median(c for _, c in self._samples)
            smoothed = int(math.floor(median + 0.5))  # round half up

            if self._reported is None:
                # First observation sets the baseline; never notify for it.
                self._reported = smoothed
                return None

            if smoothed == self._reported:
                # Value returned home — cancel any pending change.
                self._pending = None
                return None

            if self._pending is None or self._pending[0] != smoothed:
                self._pending = (smoothed, ts)
                return None

            if ts - self._pending[1] >= self._stable_sec:
                previous = self._reported
                self._reported = smoothed
                self._pending = None
                LOGGER.debug(
                    "cat count %s -> %s (confirmed over %.1fs)",
                    previous, smoothed, self._stable_sec,
                )
                return CountEvent(previous=previous, current=smoothed, timestamp=ts)

            return None