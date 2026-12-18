"""Provider routing: public model aliases -> upstream provider/model."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .errors import UnknownModelError


@dataclass(frozen=True)
class Route:
    """One resolved routing decision."""

    alias: str
    provider: str
    upstream_model: str

    def as_openai_model(self) -> dict[str, Any]:
        return {
            "id": self.alias,
            "object": "model",
            "created": 0,
            "owned_by": self.provider,
        }


def _split_target(
    target: str, default_provider: str, known_providers: set[str]
) -> tuple[str, str]:
    """'provider/model' -> (provider, model); 'model' -> (default, model).

    Groq model ids themselves contain '/' (e.g. 'openai/gpt-oss-20b'), so a
    prefix is only treated as a provider when it is actually configured.
    """
    if "/" in target:
        prefix, remainder = target.split("/", 1)
        if prefix.strip() in known_providers:
            return prefix.strip(), remainder.strip()
    return default_provider, target.strip()


class Router:
    """Resolves model names and builds the `/v1/models` catalogue.

    Configuration comes from two settings:

    - `groq_models`: upstream models exposed by the gateway.
    - `model_map`: alias -> `upstream_model` or `provider/upstream_model`.

    An alias may point at a different upstream model (e.g. "fast" ->
    "llama-3.1-8b-instant") or a different provider. The client only ever sees
    the alias; the upstream model is substituted at dispatch time.
    """

    def __init__(
        self,
        models: Sequence[str],
        model_map: Mapping[str, str],
        default_provider: str = "groq",
        providers: Sequence[str] = ("groq", "mock"),
    ) -> None:
        self.default_provider = default_provider
        self.routes: dict[str, Route] = {}
        known = set(providers) | {"groq", "mock"}

        for model in models:
            target = model_map.get(model, model)
            provider, upstream_model = _split_target(target, default_provider, known)
            self.routes[model] = Route(model, provider, upstream_model)

        for alias, target in model_map.items():
            if alias not in self.routes:
                provider, upstream_model = _split_target(target, default_provider, known)
                self.routes[alias] = Route(alias, provider, upstream_model)

    def resolve(self, model: str) -> Route:
        try:
            return self.routes[model]
        except KeyError as exc:
            available = ", ".join(sorted(self.routes)) or "none"
            raise UnknownModelError(
                f"Unknown model '{model}'. Available models: {available}.",
                model=model,
            ) from exc

    def list_models(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [route.as_openai_model() for route in self.routes.values()],
            "created": int(time.time()),
        }
