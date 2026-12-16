import pytest

from app.rate_limiters import (
    FixedWindowCounter,
    LeakyBucket,
    SlidingWindowCounter,
    SlidingWindowLog,
    TokenBucket,
)


class FakeClock:
    def __init__(self, start: float = 0.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_fixed_window_allows_up_to_limit_then_blocks():
    clock = FakeClock()
    limiter = FixedWindowCounter(limit=3, window_seconds=10, clock=clock)

    assert limiter.allow("u1").allowed is True
    assert limiter.allow("u1").allowed is True
    third = limiter.allow("u1")
    assert third.allowed is True
    assert third.remaining == 0

    blocked = limiter.allow("u1")
    assert blocked.allowed is False
    assert blocked.retry_after == pytest.approx(10.0)

    clock.advance(10)
    assert limiter.allow("u1").allowed is True


def test_fixed_window_boundary_burst_is_possible():
    # Demonstrates the known boundary-burst behavior.
    clock = FakeClock()
    limiter = FixedWindowCounter(limit=5, window_seconds=10, clock=clock)

    # Use up the limit near the end of the first window (window starts at t=9).
    clock.advance(9)
    for _ in range(5):
        assert limiter.allow("u1").allowed is True
    assert limiter.allow("u1").allowed is False

    # Next window starts at t=19: another 5 requests are allowed immediately,
    # meaning 10 requests pass in a ~10s span across the boundary.
    clock.advance(10)
    for _ in range(5):
        assert limiter.allow("u1").allowed is True


def test_sliding_window_log_blocks_until_oldest_expires():
    clock = FakeClock()
    limiter = SlidingWindowLog(limit=2, window_seconds=10, clock=clock)

    assert limiter.allow("u1").allowed is True
    clock.advance(4)
    assert limiter.allow("u1").allowed is True

    blocked = limiter.allow("u1")
    assert blocked.allowed is False
    # Oldest request was at t=0, so it expires at t=10 => retry after 6s.
    assert blocked.retry_after == pytest.approx(6.0)

    clock.advance(6)
    allowed = limiter.allow("u1")
    assert allowed.allowed is True


def test_sliding_window_counter_uses_previous_window_weight():
    clock = FakeClock()
    limiter = SlidingWindowCounter(limit=10, window_seconds=10, clock=clock)

    # 9 requests in the first window.
    for _ in range(9):
        assert limiter.allow("u1").allowed is True

    # Move to 50% into next window. Previous window contributes 9 * 0.5 = 4.5.
    clock.advance(15)  # 5 seconds into second window
    # Effective count starts at 4.5, so 5 more requests fit (4.5+5 = 9.5 < 10).
    for _ in range(5):
        res = limiter.allow("u1")
        assert res.allowed is True, f"expected allowed, got retry_after={res.retry_after}"

    # Next one should be blocked (would make effective 10.5).
    blocked = limiter.allow("u1")
    assert blocked.allowed is False
    assert blocked.retry_after > 0


def test_token_bucket_allows_burst_then_refills():
    clock = FakeClock()
    limiter = TokenBucket(capacity=5, refill_rate=1, clock=clock)  # 1 token/sec

    for _ in range(5):
        assert limiter.allow("u1").allowed is True
    blocked = limiter.allow("u1")
    assert blocked.allowed is False
    assert blocked.retry_after == pytest.approx(1.0)

    clock.advance(2)
    assert limiter.allow("u1").allowed is True
    assert limiter.allow("u1").allowed is True
    assert limiter.allow("u1").allowed is False


def test_token_bucket_cost_and_invalid_cost():
    clock = FakeClock()
    limiter = TokenBucket(capacity=10, refill_rate=1, clock=clock)
    assert limiter.allow("u1", cost=4).allowed is True
    assert limiter.allow("u1", cost=6).allowed is True
    blocked = limiter.allow("u1", cost=1)
    assert blocked.allowed is False
    with pytest.raises(ValueError):
        limiter.allow("u1", cost=0)


def test_leaky_bucket_limits_burst_and_leaks_over_time():
    clock = FakeClock()
    # Capacity 3, leaks 1 unit/sec (steady rate).
    limiter = LeakyBucket(capacity=3, leak_rate=1, clock=clock)

    assert limiter.allow("u1").allowed is True
    assert limiter.allow("u1").allowed is True
    assert limiter.allow("u1").allowed is True
    blocked = limiter.allow("u1")
    assert blocked.allowed is False
    assert blocked.retry_after == pytest.approx(1.0)

    clock.advance(1)
    assert limiter.allow("u1").allowed is True
    assert limiter.allow("u1").allowed is False


def test_leaky_bucket_rejects_cost_larger_than_capacity():
    limiter = LeakyBucket(capacity=2, leak_rate=1, clock=FakeClock())
    res = limiter.allow("u1", cost=3)
    assert res.allowed is False
    assert res.retry_after == float("inf")


def test_separate_keys_are_independent():
    clock = FakeClock()
    limiter = FixedWindowCounter(limit=1, window_seconds=60, clock=clock)
    assert limiter.allow("a").allowed is True
    assert limiter.allow("a").allowed is False
    assert limiter.allow("b").allowed is True
