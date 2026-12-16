import time
from collections import deque

from .base import RateLimitResult


class SlidingWindowLog:
    """Sliding window log

    We keep a timestamp for every request and only count the ones that still
    sit inside the last N seconds This gives accurate results with no boundary
    burst but it uses more memory since we have to hold onto each timestamp
    until it gets too old to matter
    """

    def __init__(self, limit: int, window_seconds: float, clock=time.monotonic):
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.limit = limit
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._events: dict[str, deque[float]] = {}

    def _prune(self, events: deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        # Toss out anything old enough that it no longer counts
        while events and events[0] <= cutoff:
            events.popleft()

    def allow(self, key: str = "default") -> RateLimitResult:
        now = self._clock()
        events = self._events.setdefault(key, deque())
        self._prune(events, now)

        if len(events) < self.limit:
            events.append(now)
            remaining = self.limit - len(events)
            return RateLimitResult(True, self.limit, remaining, 0.0)

        # No room left so let the caller know when the oldest one ages out
        oldest = events[0]
        retry_after = (oldest + self.window_seconds) - now
        return RateLimitResult(False, self.limit, 0, max(0.0, retry_after))

    def reset(self, key: str | None = None) -> None:
        if key is None:
            self._events.clear()
        else:
            self._events.pop(key, None)
