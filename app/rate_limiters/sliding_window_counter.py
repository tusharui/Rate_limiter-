import math
import time
from dataclasses import dataclass

from .base import RateLimitResult


@dataclass
class _WindowState:
    current_window_start: float
    current_count: int
    previous_count: int


class SlidingWindowCounter:
    """Sliding window counter.

    Middle ground between the fixed window and the full log. We only keep two
    counters (current window + previous window) and estimate how many requests
    fall in the rolling window by weighting the previous window by how much of
    it still overlaps.

    It's not perfectly exact (it assumes the previous window's traffic was spread
    out evenly), but it's close enough for most APIs and uses almost no memory.
    """

    def __init__(self, limit: int, window_seconds: float, clock=time.monotonic):
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.limit = limit
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._state: dict[str, _WindowState] = {}

    def _get_state(self, key: str, now: float) -> _WindowState:
        state = self._state.get(key)
        if state is None:
            state = _WindowState(current_window_start=now, current_count=0, previous_count=0)
            self._state[key] = state
            return state

        elapsed = now - state.current_window_start
        if elapsed < self.window_seconds:
            return state

        # We've crossed into a new window (maybe skipped a few if it was quiet).
        windows_passed = int(elapsed // self.window_seconds)
        if windows_passed == 1:
            state.previous_count = state.current_count
        else:
            # More than one whole window passed, so the old data is irrelevant.
            state.previous_count = 0
        state.current_count = 0
        state.current_window_start += windows_passed * self.window_seconds
        return state

    def _effective_count(self, state: _WindowState, now: float) -> float:
        elapsed = max(0.0, now - state.current_window_start)
        overlap_ratio = max(0.0, (self.window_seconds - elapsed) / self.window_seconds)
        # The previous window "fades out" as we move through the current one.
        return state.previous_count * overlap_ratio + state.current_count

    def allow(self, key: str = "default") -> RateLimitResult:
        now = self._clock()
        state = self._get_state(key, now)
        effective = self._effective_count(state, now)

        # Count this request as +1 and see if we'd still be within the limit.
        if effective + 1 <= self.limit + 1e-9:
            state.current_count += 1
            new_effective = self._effective_count(state, now)
            remaining = max(0, int(math.floor(self.limit - new_effective + 1e-9)))
            return RateLimitResult(True, self.limit, remaining, 0.0)

        retry_after = self._retry_after(state, now)
        return RateLimitResult(False, self.limit, 0, max(0.0, retry_after))

    def _retry_after(self, state: _WindowState, now: float) -> float:
        # Figure out how long until the decaying previous-window weight frees up space.
        elapsed = max(0.0, now - state.current_window_start)
        remaining_window = max(0.0, self.window_seconds - elapsed)

        if state.previous_count <= 0:
            # Nothing to decay; we just need the next window.
            return remaining_window

        # Solve: prev*(W - elapsed - t)/W + curr < limit  =>  t > ...
        t = (self.window_seconds - elapsed) - (
            (self.limit - state.current_count) * self.window_seconds / state.previous_count
        )
        if t <= 0:
            return 0.001  # should be basically now; nudge the caller to retry
        return min(t, remaining_window) if remaining_window > 0 else t

    def reset(self, key: str | None = None) -> None:
        if key is None:
            self._state.clear()
        else:
            self._state.pop(key, None)
