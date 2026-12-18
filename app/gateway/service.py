"""Gateway orchestration: authenticate -> route -> call provider -> normalize."""

from __future__ import annotations

import time
import uuid
from typing import Any, Mapping

from .errors import UpstreamError
from .providers import GroqProvider, MockProvider, Provider
from .routing import Route, Router


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def normalize_completion(
    data: Mapping[str, Any],
    *,
    requested_model: str,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Return an OpenAI-shaped payload regardless of provider quirks."""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        choices = [
            {
                "index": 0,
                "message": {"role": "assistant", "content": ""},
                "finish_reason": "stop",
            }
        ]

    result: dict[str, Any] = {
        "id": str(data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}"),
        "object": "chat.completion",
        "created": _as_int(data.get("created")) or int(time.time()),
        # Clients see the alias they asked for, not the upstream model name.
        "model": requested_model,
        "choices": choices,
        "usage": {
            "prompt_tokens": _as_int(usage.get("prompt_tokens")),
            "completion_tokens": _as_int(usage.get("completion_tokens")),
            "total_tokens": _as_int(usage.get("total_tokens")),
        },
    }
    if request_id:
        result["request_id"] = request_id
    if data.get("system_fingerprint"):
        result["system_fingerprint"] = data["system_fingerprint"]
    return result


class Gateway:
    """Holds providers and routes for the lifetime of the app."""

    def __init__(
        self,
        settings: Any,
        providers: dict[str, Provider] | None = None,
        router: Router | None = None,
    ) -> None:
        self.settings = settings
        names = tuple(settings.provider_names())
        self.default_provider = names[0] if names else "mock"
        self.fallback_provider = names[1] if len(names) > 1 else None

        self.providers: dict[str, Provider] = providers or self._build_providers(names)
        self.router = router or Router(
            models=settings.groq_models,
            model_map=settings.model_map(),
            default_provider=self.default_provider,
            providers=tuple(self.providers),
        )

    def _build_providers(self, names: tuple[str, ...]) -> dict[str, Provider]:
        providers: dict[str, Provider] = {}
        if "groq" in names:
            providers["groq"] = GroqProvider(
                api_key=self.settings.groq_api_key,
                base_url=self.settings.groq_base_url,
                timeout=self.settings.gateway_timeout_seconds,
            )
        if "mock" in names or not providers:
            providers["mock"] = MockProvider(models=self.settings.groq_models)
        return providers

    def list_models(self) -> dict[str, Any]:
        return self.router.list_models()

    async def chat_completions(
        self, payload: dict[str, Any], request_id: str | None = None
    ) -> tuple[dict[str, Any], str]:
        model = str(payload.get("model", ""))
        route: Route = self.router.resolve(model)

        upstream_payload = dict(payload)
        upstream_payload["model"] = route.upstream_model

        candidates = [route.provider]
        if self.fallback_provider and self.fallback_provider not in candidates:
            candidates.append(self.fallback_provider)

        last_error: UpstreamError | None = None
        for name in candidates:
            provider = self.providers.get(name)
            if provider is None:
                last_error = UpstreamError(
                    f"Provider '{name}' is not configured.",
                    provider=name,
                    retryable=True,
                )
                continue
            try:
                data = await provider.chat_completions(upstream_payload)
            except UpstreamError as exc:
                last_error = exc
                if exc.retryable and name != candidates[-1]:
                    continue
                raise
            return normalize_completion(
                data, requested_model=model, request_id=request_id
            ), name

        raise last_error or UpstreamError("No provider available.")

    async def aclose(self) -> None:
        for provider in self.providers.values():
            aclose = getattr(provider, "aclose", None)
            if aclose:
                await aclose()
