from __future__ import annotations

import os
import socket
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.redis import get_redis_client
from app.rate_limiters import RedisFixedWindowLimiter

# Each process gets an identity so you can see horizontal scaling in action.
# Run multiple uvicorn instances (different ports) behind a load balancer and
# you'll observe different instance_ids serving requests while the Redis-backed
# counter enforces a single global limit.
INSTANCE_ID = os.getenv("INSTANCE_ID", socket.gethostname())


def _client_key(request: Request, x_api_key: str | None) -> str:
    # Prefer an explicit API key; fall back to client IP. In a real system this
    # would be an authenticated user/tenant id.
    if x_api_key:
        return f"api_key:{x_api_key}"
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        # first hop is the original client
        ip = forwarded.split(",")[0].strip()
    else:
        ip = request.client.host if request.client else "unknown"
    return f"ip:{ip}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    redis_client = get_redis_client(settings.redis_url)
    app.state.settings = settings
    app.state.redis = redis_client
    # One shared limiter instance per process. The *state* is not in this object;
    # it's in Redis, which is why multiple app instances stay consistent.
    app.state.limiter = RedisFixedWindowLimiter(
        redis_client=redis_client,
        limit=settings.default_limit,
        window_seconds=settings.default_window_seconds,
        prefix=settings.redis_prefix,
    )
    try:
        # Fail loudly on bad Redis config at startup.
        redis_client.ping()
    except Exception:
        # Don't crash the app here; health endpoint will report the issue.
        pass
    yield
    try:
        redis_client.close()
    except Exception:
        pass


app = FastAPI(
    title="Distributed Rate Limiter",
    description=(
        "A small FastAPI service that enforces rate limits using Redis as shared "
        "state so limits hold across horizontally scaled instances."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


def get_limiter(request: Request) -> RedisFixedWindowLimiter:
    return request.app.state.limiter


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    # Skip health/docs so the service can be observed without consuming quota.
    if request.url.path in {"/health", "/docs", "/openapi.json"}:
        return await call_next(request)

    limiter: RedisFixedWindowLimiter = request.app.state.limiter
    key = _client_key(request, request.headers.get("x-api-key"))
    result = limiter.allow(key)

    # Standard rate-limit headers help clients back off gracefully.
    headers = {
        "X-RateLimit-Limit": str(result.limit),
        "X-RateLimit-Remaining": str(result.remaining),
        "X-RateLimit-Reset-After": str(int(math_ceil(result.retry_after))),
        "X-App-Instance": INSTANCE_ID,
    }

    if not result.allowed:
        headers["Retry-After"] = str(int(math_ceil(result.retry_after)))
        return JSONResponse(
            status_code=429,
            content={
                "detail": "Rate limit exceeded. Try again later.",
                "limit": result.limit,
                "retry_after_seconds": result.retry_after,
                "key": key,
                "instance": INSTANCE_ID,
            },
            headers=headers,
        )

    response = await call_next(request)
    for k, v in headers.items():
        response.headers[k] = v
    return response


def math_ceil(value: float) -> int:
    # Tiny local helper to avoid importing math in the middleware body above in a
    # confusing way and to keep Retry-After as a whole number of seconds.
    if value <= 0:
        return 0
    import math

    return int(math.ceil(value))


@app.get("/health")
def health(request: Request):
    redis_ok = True
    redis_error = None
    try:
        request.app.state.redis.ping()
    except Exception as exc:
        redis_ok = False
        redis_error = str(exc)
    return {
        "status": "ok" if redis_ok else "degraded",
        "instance": INSTANCE_ID,
        "redis": {"ok": redis_ok, "error": redis_error},
    }


@app.get("/")
def root():
    return {
        "message": "Distributed rate limiter is running.",
        "instance": INSTANCE_ID,
        "how": "Send requests to /api/resource. Limits are enforced via Redis so they are shared across instances.",
    }


@app.get("/api/resource")
def protected_resource(request: Request, x_api_key: str | None = Header(default=None)):
    """An example protected endpoint.

    The actual limiting happens in middleware; this handler just returns a payload
    so you can see which instance served the request.
    """
    key = _client_key(request, x_api_key)
    limiter: RedisFixedWindowLimiter = request.app.state.limiter
    state = limiter.peek(key)
    return {
        "ok": True,
        "instance": INSTANCE_ID,
        "key": key,
        "limit": state.limit,
        "remaining": state.remaining,
        "window_resets_in_seconds": state.retry_after,
    }


@app.get("/api/limit/{key}")
def inspect_limit(key: str, limiter: RedisFixedWindowLimiter = Depends(get_limiter)):
    """Inspect current counter state for a key (does not consume quota)."""
    state = limiter.peek(key)
    return {
        "key": key,
        "allowed": state.allowed,
        "limit": state.limit,
        "remaining": state.remaining,
        "window_resets_in_seconds": state.retry_after,
        "instance": INSTANCE_ID,
    }


@app.delete("/api/limit/{key}")
def reset_limit(key: str, limiter: RedisFixedWindowLimiter = Depends(get_limiter)):
    """Reset the current window for a key (admin/testing helper)."""
    limiter.reset(key)
    return {"reset": True, "key": key, "instance": INSTANCE_ID}
