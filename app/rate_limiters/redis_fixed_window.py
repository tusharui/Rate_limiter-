from __future__ import annotations

import math
import time
from typing import Protocol

from .base import RateLimitResult


class RedisLike(Protocol):
    """Small subset of the redis-py client we rely on.

    Using a protocol keeps the limiter testable (fakeredis) and decoupled from a
    specific Redis client implementation.
    """

    def eval(self, script: str, numkeys: int, *keys_and_args): ...
    def get(self, name: str): ...
    def ttl(self, name: str): ...


# Atomic fixed-window increment.
#
# Why Lua? The check-then-act sequence (read count, decide, increment, set expiry)
# must be a single atomic operation. Without it two app instances can read the same
# count at the same time and both allow a request, blowing past the limit (a race
# condition). Redis executes a Lua script atomically, so no other command can run
# in the middle.
#
# KEYS[1] = counter key
# ARGV[1] = limit
# ARGV[2] = window size in ms (also used as TTL on first hit)
# ARGV[3] = cost
# returns: {allowed (0/1), remaining, window_ttl_ms, current_count}
_FIXED_WINDOW_LUA = r"""
local key = KEYS[1]
local limit = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])

local current = tonumber(redis.call('GET', key) or '0')
local next_count = current + cost

if next_count <= limit then
  local new_count = redis.call('INCRBY', key, cost)
  -- Only set the TTL when the key is first created. This keeps a single fixed
  -- window boundary (and avoids extending the window on every request).
  if new_count == cost then
    redis.call('PEXPIRE', key, window_ms)
  else
    local pttl = redis.call('PTTL', key)
    -- Defensive: if the key somehow lost its TTL, restore it so it doesn't leak.
    if pttl < 0 then
      redis.call('PEXPIRE', key, window_ms)
    end
  end
  local remaining = limit - new_count
  local ttl = redis.call('PTTL', key)
  if ttl < 0 then ttl = window_ms end
  return {1, remaining, ttl, new_count}
end

local ttl = redis.call('PTTL', key)
if ttl < 0 then ttl = window_ms end
local remaining = limit - current
if remaining < 0 then remaining = 0 end
return {0, remaining, ttl, current}
"""


class RedisFixedWindowLimiter:
    """Distributed fixed-window counter backed by Redis.

    This is the "distributed" counterpart to the in-memory FixedWindowCounter.

    - Redis is the shared state: every app instance talks to the same Redis, so
      limits are enforced globally, not per-process.
    - The counter update is atomic (Lua script), which removes the race condition
      between "read count" and "increment count".
    - The key is a distributed counter: a single integer in Redis representing how
      many requests a subject has made in the current window.
    - Consistency: a request is either counted or rejected based on the same
      atomic read; we never double-count and never allow over the limit because of
      concurrent writers.
    - Horizontal scaling: because the app is stateless and all state lives in
      Redis, you can run N identical instances behind a load balancer and the
      limit still holds.
    """

    name = "fixed_window"

    def __init__(
        self,
        redis_client: RedisLike,
        limit: int,
        window_seconds: float,
        prefix: str = "rate_limit",
    ):
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.redis = redis_client
        self.limit = int(limit)
        self.window_seconds = float(window_seconds)
        self.window_ms = int(self.window_seconds * 1000)
        self.prefix = prefix

    def _key(self, key: str) -> str:
        # One counter per subject per window. The window bucket is derived from
        # wall-clock time so every instance agrees on the same window boundary.
        window_id = int(time.time() // self.window_seconds)
        return f"{self.prefix}:{self.name}:{key}:{window_id}"

    def allow(self, key: str = "default", cost: int = 1) -> RateLimitResult:
        if cost < 1:
            raise ValueError("cost must be >= 1")

        redis_key = self._key(key)
        # EVAL runs the Lua script atomically on the Redis server.
        allowed, remaining, ttl_ms, _count = self.redis.eval(
            _FIXED_WINDOW_LUA,
            1,
            redis_key,
            self.limit,
            self.window_ms,
            cost,
        )

        is_allowed = bool(int(allowed))
        remaining = max(0, int(remaining))
        reset_after = max(0.0, int(ttl_ms) / 1000.0)
        # retry_after stays 0 for accepted requests (nothing to wait for), but the
        # window TTL is always reported so clients know when quota refreshes.
        retry_after = 0.0 if is_allowed else reset_after
        return RateLimitResult(is_allowed, self.limit, remaining, retry_after, reset_after)

    def peek(self, key: str = "default") -> RateLimitResult:
        """Read the current state without consuming quota.

        This is a non-atomic read (GET + PTTL) which is fine for observability;
        the actual enforcement decision always goes through `allow()`.
        """
        redis_key = self._key(key)
        raw = self.redis.get(redis_key)
        count = int(raw) if raw is not None else 0
        remaining = max(0, self.limit - count)
        ttl = self.redis.ttl(redis_key)
        # ttl: -2 missing, -1 no expiry
        reset_in = float(ttl) if ttl and ttl > 0 else 0.0
        return RateLimitResult(
            count < self.limit, self.limit, remaining, 0.0, reset_in
        )

    def reset(self, key: str = "default") -> None:
        # Best-effort helper for tests/admin. Delete the current window key.
        self.redis.eval(
            "return redis.call('DEL', KEYS[1])", 1, self._key(key)
        )
