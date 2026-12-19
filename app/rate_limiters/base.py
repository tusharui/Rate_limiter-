from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitResult:
    """What the limiter decided for a single request."""

    allowed: bool
    limit: int
    remaining: int
    retry_after: float = 0.0  # seconds to wait before retrying (0 when allowed)
    # Seconds until the current window resets, regardless of whether the request
    # was allowed. Distinct from retry_after so headers can report the real reset
    # time after an accepted request too.
    reset_after: float = 0.0
