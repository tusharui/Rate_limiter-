import time
from dataclasses import dataclass

from .base import RateLimitResult


@dataclass
class _BucketState:
    tokens: float
    last_refill: float


class TokenBucket:
    """Token bucket.

    Think of a bucket that continuously fills with tokens at a steady rate, up
    to a max capacity. Each request spends tokens. If the bucket has enough,
    the request goes through; if not, it has to wait for a refill.

    This is nice when you want to allow short bursts (a client can spend saved-up
    tokens quickly) but still enforce an average rate over time.
    """

    def __init__(self, capacity: int, refill_rate: float, clock=time.monotonic):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if refill_rate <= 0:
            raise ValueError("refill_rate must be > 0 (tokens per second)")
        self.capacity = int(capacity)
        self.refill_rate = float(refill_rate)  # tokens added per second
        self._clock = clock
        self._state: dict[str, _BucketState] = {}

    def _get_state(self, key: str, now: float) -> _BucketState:
        state = self._state.get(key)
        if state is None:
            # Start full so a new client can make a small burst right away.
            state = _BucketState(tokens=float(self.capacity), last_refill=now)
            self._state[key] = state
            return state

        # Top up based on how much time passed since we last checked.
        elapsed = max(0.0, now - state.last_refill)
        if elapsed > 0:
            state.tokens = min(float(self.capacity), state.tokens + elapsed * self.refill_rate)
            state.last_refill = now
        return state

    def allow(self, key: str = "default", cost: float = 1.0) -> RateLimitResult:
        if cost <= 0:
            raise ValueError("cost must be > 0")
        if cost > self.capacity:
            # Can't ever satisfy this request even with a full bucket.
            return RateLimitResult(False, self.capacity, 0, float("inf"))

        now = self._clock()
        state = self._get_state(key, now)

        if state.tokens + 1e-9 >= cost:
            state.tokens -= cost
            remaining = int(state.tokens)
            return RateLimitResult(True, self.capacity, remaining, 0.0)

        deficit = cost - state.tokens
        retry_after = deficit / self.refill_rate
        return RateLimitResult(False, self.capacity, int(state.tokens), retry_after)

    def reset(self, key: str | None = None) -> None:
        if key is None:
            self._state.clear()
        else:
            self._state.pop(key, None)
