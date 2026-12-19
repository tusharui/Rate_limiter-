import os
import threading
import uuid

import pytest
import redis

from app.rate_limiters import RedisFixedWindowLimiter


def _redis_client():
    """Use a real Redis instance for tests.

    Set REDIS_URL to point somewhere else if needed. Tests clean up their own
    keys (unique prefix per test run) so they are safe to run against a local
    dev Redis.
    """
    url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    client = redis.Redis.from_url(url, decode_responses=True)
    try:
        client.ping()
    except Exception as exc:
        pytest.skip(f"Redis not available at {url}: {exc}")
    return client


@pytest.fixture()
def redis_client():
    client = _redis_client()
    prefix = f"test:rl:{uuid.uuid4().hex}"
    yield client, prefix
    # Cleanup keys created by this test run.
    for key in client.scan_iter(match=f"{prefix}:*"):
        client.delete(key)


def test_distributed_fixed_window_allows_up_to_limit(redis_client):
    r, prefix = redis_client
    limiter = RedisFixedWindowLimiter(r, limit=3, window_seconds=60, prefix=prefix)

    first = limiter.allow("user:1")
    assert first.allowed is True
    # The window TTL is reported even on accepted requests; retry_after is not.
    assert 0 < first.reset_after <= 60
    assert first.retry_after == 0
    assert limiter.allow("user:1").allowed is True
    third = limiter.allow("user:1")
    assert third.allowed is True
    assert third.remaining == 0

    blocked = limiter.allow("user:1")
    assert blocked.allowed is False
    assert blocked.remaining == 0
    assert blocked.retry_after >= 0


def test_distributed_fixed_window_separate_keys(redis_client):
    r, prefix = redis_client
    limiter = RedisFixedWindowLimiter(r, limit=1, window_seconds=60, prefix=prefix)

    assert limiter.allow("a").allowed is True
    assert limiter.allow("a").allowed is False
    # Different key has its own counter (distributed counter is per-key).
    assert limiter.allow("b").allowed is True


def test_distributed_fixed_window_peek_does_not_consume(redis_client):
    r, prefix = redis_client
    limiter = RedisFixedWindowLimiter(r, limit=2, window_seconds=60, prefix=prefix)

    assert limiter.peek("u").remaining == 2
    assert limiter.allow("u").allowed is True
    peek = limiter.peek("u")
    assert peek.remaining == 1
    # peek must not consume quota
    assert limiter.peek("u").remaining == 1


def test_distributed_fixed_window_reset(redis_client):
    r, prefix = redis_client
    limiter = RedisFixedWindowLimiter(r, limit=1, window_seconds=60, prefix=prefix)

    assert limiter.allow("u").allowed is True
    assert limiter.allow("u").allowed is False
    limiter.reset("u")
    assert limiter.allow("u").allowed is True


def test_shared_state_across_instances(redis_client):
    """Two limiter instances pointing at the same Redis share state.

    This models horizontal scaling: multiple app processes/containers each have
    their own limiter object but no local state; Redis is the single source of
    truth, so limits are enforced consistently across instances.
    """
    r, prefix = redis_client
    a = RedisFixedWindowLimiter(r, limit=2, window_seconds=60, prefix=prefix)
    b = RedisFixedWindowLimiter(r, limit=2, window_seconds=60, prefix=prefix)

    assert a.allow("user:42").allowed is True
    assert b.allow("user:42").allowed is True
    # Third request hits a different "instance" but the shared Redis counter is
    # already at the limit, so it must be rejected.
    denied = a.allow("user:42")
    assert denied.allowed is False
    assert denied.remaining == 0


def test_atomicity_under_concurrency_no_over_allow(redis_client):
    """Simulate many app instances/threads hitting the same shared Redis.

    This is the core race-condition test: with a non-atomic read-then-write,
    concurrent workers can both see "under limit" and both increment, exceeding
    the limit. The Lua script makes the check+increment atomic, so we must see
    exactly `limit` allowed requests no matter the interleaving.
    """
    r, prefix = redis_client
    limit = 50
    total_attempts = 200
    limiter = RedisFixedWindowLimiter(r, limit=limit, window_seconds=60, prefix=prefix)

    results = []
    lock = threading.Lock()
    barrier = threading.Barrier(total_attempts)

    def worker():
        # Maximize contention: all threads start the request at the same moment.
        barrier.wait()
        res = limiter.allow("shared-key")
        with lock:
            results.append(res.allowed)

    threads = [threading.Thread(target=worker) for _ in range(total_attempts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    allowed_count = sum(1 for allowed in results if allowed)
    denied_count = sum(1 for allowed in results if not allowed)

    assert allowed_count == limit
    assert denied_count == total_attempts - limit

    # The stored counter must also equal the limit (no over-count / no lost update).
    state = limiter.peek("shared-key")
    assert state.remaining == 0


def test_window_resets_after_expiry(redis_client):
    """A real TTL proves the distributed counter is windowed, not permanent."""
    r, prefix = redis_client
    limiter = RedisFixedWindowLimiter(r, limit=1, window_seconds=1, prefix=prefix)

    assert limiter.allow("u").allowed is True
    assert limiter.allow("u").allowed is False

    # Wait for the real Redis key to expire.
    import time

    time.sleep(1.2)
    assert limiter.allow("u").allowed is True


def test_invalid_args(redis_client):
    r, prefix = redis_client
    with pytest.raises(ValueError):
        RedisFixedWindowLimiter(r, limit=0, window_seconds=60, prefix=prefix)
    with pytest.raises(ValueError):
        RedisFixedWindowLimiter(r, limit=1, window_seconds=0, prefix=prefix)

    limiter = RedisFixedWindowLimiter(r, limit=1, window_seconds=60, prefix=prefix)
    with pytest.raises(ValueError):
        limiter.allow("u", cost=0)
