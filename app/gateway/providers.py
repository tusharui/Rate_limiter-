"""Model provider adapters.

A provider is anything that can answer a chat-completions request. Groq is the
real provider used here; its REST API is OpenAI-compatible, so the adapter is
small. A mock provider keeps the gateway runnable/testable without network or
credentials and doubles as a fallback target.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Protocol

import httpx

from .errors import UpstreamError


class Provider(Protocol):
    name: str

    async def chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    async def list_models(self) -> list[dict[str, Any]]: ...


def _status_to_gateway(status: int) -> int:
    """Map upstream HTTP codes to codes safe to expose to gateway clients."""
    if status in {400, 404, 422}:
        return status
    if status == 429:
        return 429
    # Auth/quota/5xx issues at the provider are gateway infrastructure problems.
    return 502


def _message_from(body: Any, fallback: str) -> str:
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
        if body.get("message"):
            return str(body["message"])
    return fallback


def _raise_for_response(response: httpx.Response, provider: str) -> None:
    if response.is_success:
        return
    try:
        body = response.json()
    except ValueError:
        body = None
    message = _message_from(body, f"{provider} returned HTTP {response.status_code}")
    raise UpstreamError(
        message,
        status_code=_status_to_gateway(response.status_code),
        retryable=response.status_code == 429 or response.status_code >= 500,
        provider=provider,
    )


class GroqProvider:
    """Talks to Groq's OpenAI-compatible API: /chat/completions and /models."""

    name = "groq"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        # Set auth per request as well as on owned clients: an injected client
        # (used in tests) may not carry our headers.
        self._auth_headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=base_url, headers=self._auth_headers, timeout=timeout
        )

    async def chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(
                "/chat/completions", json=payload, headers=self._auth_headers
            )
        except httpx.HTTPError as exc:
            raise UpstreamError(
                f"Groq request failed: {exc}", provider=self.name, retryable=True
            ) from exc
        _raise_for_response(response, self.name)
        data = response.json()
        if not isinstance(data, dict):
            raise UpstreamError(
                "Groq returned a malformed chat completion",
                provider=self.name,
                retryable=False,
            )
        return data

    async def list_models(self) -> list[dict[str, Any]]:
        try:
            response = await self._client.get("/models", headers=self._auth_headers)
        except httpx.HTTPError as exc:
            raise UpstreamError(
                f"Groq model lookup failed: {exc}", provider=self.name, retryable=True
            ) from exc
        _raise_for_response(response, self.name)
        data = response.json()
        items = data.get("data", []) if isinstance(data, dict) else []
        return [item for item in items if isinstance(item, dict)]

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class MockProvider:
    """Deterministic offline provider; useful for demos and as a fallback."""

    name = "mock"

    def __init__(self, models: tuple[str, ...] = ()) -> None:
        self.models = tuple(models)

    async def chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        model = str(payload.get("model", "mock-model"))
        messages = payload.get("messages") or []
        last_user = ""
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                content = message.get("content", "")
                last_user = content if isinstance(content, str) else str(content)
                break
        text = f"[mock:{model}] {last_user}"
        prompt_tokens = max(1, len(last_user) // 4)
        completion_tokens = max(1, len(text) // 4)
        return {
            "id": f"chatcmpl-mock-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def list_models(self) -> list[dict[str, Any]]:
        return [
            {"id": model, "object": "model", "owned_by": self.name}
            for model in self.models
        ]

    async def aclose(self) -> None:
        return None
