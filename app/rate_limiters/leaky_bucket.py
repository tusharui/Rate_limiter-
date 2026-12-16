import time
from dataclasses import dataclass

from .base import RateLimitResult


@dataclass
class _BucketState:
    level: float  # how much "water" is currently in the bucket
    last_leak: float


class LeakyBucket:
    """Leaky bucket (as a meter).

    Picture a bucket with a small hole in the bottom. Requests pour water in;
    the bucket leaks at a constant rate. If there's room, we accept the request.
    If the bucket is full, it overflows and we reject.

    The leak rate gives you a smooth, steady output rate, which is handy when
    you want to protect a downstream service from bursts.
    """

    def __init__(self, capacity: int, leak_rate: float, clock=time.monotonic):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if leak_rate <= 0:
            raise ValueError("leak_rate must be > 0 (units per second)")
        self.capacity = int(capacity)
        self.leak_rate = float(leak_rate)  # units drained per second
        self._clock = clock
        self._state: dict[str, _BucketState] = {}

    def _get_state(self, key: str, now: float) -> _BucketState:
        state = self._state.get(key)
        if state is None:
            state = _BucketState(level=0.0, last_leak=now)
            self._state[key] = state
            return state

        # Let the bucket drain since the last time we looked at it.
        elapsed = max(0.0, now - state.last_leak)
        if elapsed > 0:
            leaked = elapsed * self.leak_rate
            state.level = max(0.0, state.level - leaked)
            state.last_leak = now
        return state

    def allow(self, key: str = "default", cost: float = 1.0) -> RateLimitResult:
        if cost <= 0:
            raise ValueError("cost must be > 0")
        if cost > self.capacity:
            # This would never fit, no matter how long we wait for draining.
            return RateLimitResult(False, self.capacity, 0, float("inf"))

        now = self._clock()
        state = self._get_state(key, now)

        if state.level + cost <= self.capacity + 1e-9:
            state.level += cost
            remaining = int(self.capacity - state.level)
            return RateLimitResult(True, self.capacity, max(0, remaining), 0.0)

        # Tell the caller how long until enough has leaked to make room.
        overflow = (state.level + cost) - self.capacity
        retry_after = overflow / self.leak_rate
        remaining = int(max(0.0, self.capacity - state.level))
        return RateLimitResult(False, self.capacity, remaining, max(0.0, retry_after))

    def reset(self, key: str | None = None) -> None:
        if key is None:
            self._state.clear()
        else:
            self._state.pop(key, None)
