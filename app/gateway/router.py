"""OpenAI-compatible HTTP endpoints exposed by the gateway."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from .auth import Principal, require_principal
from .errors import BadRequestError
from .schemas import ChatCompletionRequest
from .service import Gateway

router = APIRouter(prefix="/v1", tags=["openai-compatible"])


@router.get("/models")
async def list_models(
    request: Request, principal: Principal = Depends(require_principal)
) -> dict:
    """List models available through this gateway (OpenAI `/v1/models`)."""
    gateway: Gateway = request.app.state.gateway
    return gateway.list_models()


@router.post("/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    principal: Principal = Depends(require_principal),
) -> JSONResponse:
    """OpenAI-compatible chat completions, routed to Groq by default."""
    payload = body.to_provider_payload()
    if payload.get("stream"):
        raise BadRequestError(
            "stream=true is not supported by this gateway yet; use stream=false."
        )

    gateway: Gateway = request.app.state.gateway
    data, provider = await gateway.chat_completions(
        payload, request_id=getattr(request.state, "request_id", None)
    )
    return JSONResponse(
        content=data,
        headers={
            "X-Gateway-Provider": provider,
            "X-Gateway-Model": str(payload["model"]),
        },
    )
