from __future__ import annotations

import redis

from .config import get_settings


def get_redis_client(url: str | None = None) -> redis.Redis:
    """Create a Redis client.

    A single Redis endpoint acts as the shared state for all horizontally scaled
    app instances. In production this would typically point at a Redis cluster /
    managed Redis with replication, but the access pattern stays the same.
    """
    settings = get_settings()
    return redis.Redis.from_url(
        url or settings.redis_url,
        decode_responses=True,
        # Short timeouts so a rate-limit check fails fast instead of hanging a
        # request when the shared state store is unhealthy.
        socket_timeout=1.0,
        socket_connect_timeout=1.0,
    )
