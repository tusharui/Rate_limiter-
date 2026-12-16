import time
from dataclasses import dataclass

from .base import RateLimitResult


@dataclass
class _WindowState:
    window_start: float
    count: int


class FixedWindowCounter:
    """Fixed window counter.

    The simplest option: count requests in a fixed time bucket (say, per minute).
    It's cheap and easy to reason about, but it has the classic boundary problem
    where a client can burn a full quota at the end of one window and again at
    the start of the next.
    """

    def __init__(self, limit: int, window_seconds: float, clock=time.monotonic):
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.limit = limit
        self.window_seconds = float(window_seconds)
        self._clock = clock
        # In-memory state is fine for a single process; in prod this lives in Redis.
        self._state: dict[str, _WindowState] = {}

    def allow(self, key: str = "default", cost: int = 1) -> RateLimitResult:
        if cost < 1:
            raise ValueError("cost must be >= 1")
        now = self._clock()
        state = self._state.get(key)

        # New key, or we've rolled into a new window.
        if state is None or now >= state.window_start + self.window_seconds:
            state = _WindowState(window_start=now, count=0)
            self._state[key] = state

        if state.count + cost <= self.limit:
            state.count += cost
            remaining = self.limit - state.count
            return RateLimitResult(True, self.limit, remaining, 0.0)

        retry_after = (state.window_start + self.window_seconds) - now
        return RateLimitResult(False, self.limit, 0, max(0.0, retry_after))

    def reset(self, key: str | None = None) -> None:
        if key is None:
            self._state.clear()
        else:
            self._state.pop(key, None)
