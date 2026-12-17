import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Shared Redis instance is what makes the limiter "distributed": every app
    # instance reads/writes the same counters instead of keeping its own memory.
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    redis_prefix: str = os.getenv("REDIS_PREFIX", "rate_limit")
    # Default policy used by the demo API.
    default_limit: int = int(os.getenv("RATE_LIMIT", "10"))
    default_window_seconds: int = int(os.getenv("RATE_WINDOW_SECONDS", "60"))


def get_settings() -> Settings:
    return Settings()
