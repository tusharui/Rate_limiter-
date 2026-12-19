from __future__ import annotations

import math
import os
import socket
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.redis import get_redis_client
from app.gateway import Gateway, GatewayAuth, Principal
from app.gateway.auth import require_principal
from app.gateway.errors import AuthError, error_payload, register_exception_handlers
from app.gateway.router import router as gateway_router
from app.rate_limiters import RedisFixedWindowLimiter

# Each process gets an identity so you can see horizontal scaling in action.
# Run multiple uvicorn instances (different ports) behind a load balancer and
# you'll observe different instance_ids serving requests while the Redis-backed
# counter enforces a single global limit.
INSTANCE_ID = os.getenv("INSTANCE_ID", socket.gethostname())
EXEMPT_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}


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


def _rate_limit_key(request: Request) -> str:
    """Use the authenticated principal when available, never the raw secret."""
    principal: Principal | None = getattr(request.state, "principal", None)
    if principal is not None:
        if not principal.anonymous:
            return f"api_key:{principal.id}"
        return _client_key(request, request.headers.get("x-api-key"))
    return _client_key(request, request.headers.get("x-api-key"))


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
    # Gateway components are also process-local config/adapters; provider
    # clients and routers are safe to share across requests.
    app.state.auth = GatewayAuth(settings.gateway_api_keys)
    app.state.gateway = Gateway(settings)
    try:
        # Fail loudly on bad Redis config at startup.
        redis_client.ping()
    except Exception:
        # Don't crash the app here; health endpoint will report the issue.
        pass
    try:
        yield
    finally:
        await app.state.gateway.aclose()
        try:
            redis_client.close()
        except Exception:
            pass


app = FastAPI(
    title="AI Gateway + Distributed Rate Limiter",
    description=(
        "A FastAPI AI gateway with OpenAI-compatible endpoints, Groq provider "
        "routing, API-key authentication, and Redis-backed rate limiting that "
        "holds across horizontally scaled instances."
    ),
    version="0.2.0",
    lifespan=lifespan,
)
register_exception_handlers(app)
app.include_router(gateway_router)


def get_limiter(request: Request) -> RedisFixedWindowLimiter:
    return request.app.state.limiter


@app.middleware("http")
async def gateway_lifecycle_middleware(request: Request, call_next):
    """The full request/response lifecycle, in one place.

    1. Skip observability routes so they never consume quota.
    2. Authenticate the client and attach a Principal.
    3. Enforce the shared Redis rate limit for that principal.
    4. Forward to the route, which selects a provider and calls the upstream.
    5. Stamp correlation/observability headers on every response.
    """
    if request.url.path in EXEMPT_PATHS:
        return await call_next(request)

    request_id = uuid.uuid4().hex
    request.state.request_id = request_id
    headers = {
        "X-Request-Id": request_id,
        "X-Gateway-Instance": INSTANCE_ID,
    }

    # Authentication happens before quota so a bad key never consumes quota.
    try:
        principal: Principal = request.app.state.auth.authenticate(
            request.headers.get("authorization"), request.headers.get("x-api-key")
        )
    except AuthError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=error_payload(
                exc.message,
                exc.error_type,
                exc.code,
                request_id=request_id,
            ),
            headers={**headers, "WWW-Authenticate": "Bearer"},
        )
    request.state.principal = principal
    headers["X-Gateway-Principal"] = principal.label

    limiter: RedisFixedWindowLimiter = request.app.state.limiter
    key = _rate_limit_key(request)
    result = limiter.allow(key)

    # Standard rate-limit headers help clients back off gracefully.
    # Retry-After is only meaningful when blocked; Reset-After reports when the
    # window refreshes and must be correct on accepted requests as well.
    retry_after = int(math.ceil(result.retry_after))
    reset_after = int(math.ceil(result.reset_after))
    rate_headers = {
        "X-RateLimit-Limit": str(result.limit),
        "X-RateLimit-Remaining": str(result.remaining),
        "X-RateLimit-Reset-After": str(reset_after),
    }
    headers.update(rate_headers)

    if not result.allowed:
        headers["Retry-After"] = str(retry_after)
        return JSONResponse(
            status_code=429,
            content={
                **error_payload(
                    "Rate limit exceeded. Try again later.",
                    "rate_limit_error",
                    "rate_limit_exceeded",
                    request_id=request_id,
                ),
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


@app.get("/health")
def health(request: Request):
    redis_ok = True
    redis_error = None
    try:
        request.app.state.redis.ping()
    except Exception as exc:
        redis_ok = False
        redis_error = str(exc)
    gateway: Gateway = request.app.state.gateway
    auth: GatewayAuth = request.app.state.auth
    return {
        "status": "ok" if redis_ok else "degraded",
        "instance": INSTANCE_ID,
        "redis": {"ok": redis_ok, "error": redis_error},
        "gateway": {
            "providers": sorted(gateway.providers),
            "routes": sorted(gateway.router.routes),
            "auth_required": bool(auth._known),
        },
    }


@app.get("/")
def root():
    return {
        "message": "AI gateway is running.",
        "instance": INSTANCE_ID,
        "endpoints": ["/v1/models", "/v1/chat/completions"],
        "how": (
            "Send OpenAI-compatible requests to /v1/chat/completions. Groq is the "
            "default upstream provider; Redis enforces limits across instances."
        ),
    }


@app.get("/api/resource")
def protected_resource(request: Request, x_api_key: str | None = Header(default=None)):
    """An example protected endpoint.

    The actual limiting happens in middleware; this handler just returns a payload
    so you can see which instance served the request.
    """
    key = _rate_limit_key(request)
    limiter: RedisFixedWindowLimiter = request.app.state.limiter
    state = limiter.peek(key)
    return {
        "ok": True,
        "instance": INSTANCE_ID,
        "key": key,
        "limit": state.limit,
        "remaining": state.remaining,
        "window_resets_in_seconds": state.reset_after,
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
        "window_resets_in_seconds": state.reset_after,
        "instance": INSTANCE_ID,
    }


@app.delete("/api/limit/{key}")
def reset_limit(key: str, limiter: RedisFixedWindowLimiter = Depends(get_limiter)):
    """Reset the current window for a key (admin/testing helper)."""
    limiter.reset(key)
    return {"reset": True, "key": key, "instance": INSTANCE_ID}
