"""OpenAI-style error types and FastAPI exception handlers"""

from __future__ import annotations

import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class GatewayError(Exception):
    """Base class for errors the gateway can explain to a client."""

    status_code = 400
    error_type = "invalid_request_error"
    code = "invalid_request"

    def __init__(self, message: str, **extra: object) -> None:
        super().__init__(message)
        self.message = message
        self.extra = extra


class AuthError(GatewayError):
    status_code = 401
    error_type = "invalid_request_error"
    code = "invalid_api_key"


class UnknownModelError(GatewayError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "model_not_found"


class BadRequestError(GatewayError):
    status_code = 400
    error_type = "invalid_request_error"
    code = "invalid_request"


class UpstreamError(GatewayError):
    """An upstream call failed. Kept distinct from local validation errors."""

    status_code = 502
    error_type = "upstream_error"
    code = "provider_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = True,
        provider: str = "",
        **extra: object,
    ) -> None:
        super().__init__(message, **extra)
        if status_code is not None:
            self.status_code = status_code
        self.retryable = retryable
        self.provider = provider


def error_payload(
    message: str,
    error_type: str,
    code: str,
    *,
    request_id: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Shape errors like OpenAI does plus a request id for support/debugging."""
    error = {
        "message": message,
        "type": error_type,
        "code": code,
    }
    if request_id:
        error["request_id"] = request_id
    if extra:
        error.update(extra)
    # `detail` keeps compatibility with the original rate-limiter demo clients.
    return {"error": error, "detail": message}


def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
    headers: dict[str, str] = {}
    if isinstance(exc, AuthError):
        headers["WWW-Authenticate"] = "Bearer"
    if isinstance(exc, UpstreamError) and exc.retryable:
        headers["Retry-After"] = "1"
    return JSONResponse(
        status_code=exc.status_code,
        content=error_payload(
            exc.message,
            exc.error_type,
            exc.code,
            request_id=_request_id(request),
            extra=exc.extra or None,
        ),
        headers=headers,
    )


async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    first = exc.errors()[0] if exc.errors() else {}
    loc = ".".join(str(part) for part in first.get("loc", []) if part != "body")
    message = f"Invalid request{': ' + loc if loc else ''}: {first.get('msg', 'bad payload')}"
    return JSONResponse(
        status_code=400,
        content=error_payload(
            message,
            "invalid_request_error",
            "invalid_request",
            request_id=_request_id(request),
        ),
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(GatewayError, gateway_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
