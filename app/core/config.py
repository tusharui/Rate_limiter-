import json
import os
from dataclasses import dataclass, field


def _csv(name: str, default: str = "") -> tuple[str, ...]:
    return tuple(item.strip() for item in os.getenv(name, default).split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    # Shared Redis instance is what makes the limiter "distributed": every app
    # instance reads/writes the same counters instead of keeping its own memory.
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    redis_prefix: str = os.getenv("REDIS_PREFIX", "rate_limit")
    # Default policy used by the demo API.
    default_limit: int = int(os.getenv("RATE_LIMIT", "10"))
    default_window_seconds: int = int(os.getenv("RATE_WINDOW_SECONDS", "60"))

    # --- AI gateway settings -------------------------------------------------
    # Keys clients present to the gateway (Authorization: Bearer <key> or
    # X-API-Key). Empty in dev mode => requests are accepted as "anonymous".
    gateway_api_keys: tuple[str, ...] = field(
        default_factory=lambda: _csv("GATEWAY_API_KEYS")
    )
    # Groq exposes an OpenAI-compatible REST API, so the same request/response
    # shapes work against it. Only the base URL and model names change.
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_base_url: str = os.getenv(
        "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
    )
    groq_models: tuple[str, ...] = field(
        default_factory=lambda: _csv(
            "GROQ_MODELS",
            "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b,allam-2-7b",
        )
    )
    # alias -> "upstream-model" or "provider/upstream-model".
    # e.g. {"fast": "openai/gpt-oss-20b", "smart": "groq/openai/gpt-oss-120b"}
    gateway_model_map_json: str = os.getenv(
        "GATEWAY_MODEL_MAP",
        '{"fast": "openai/gpt-oss-20b", "smart": "openai/gpt-oss-120b"}',
    )
    gateway_fallback_provider: str = os.getenv("GATEWAY_FALLBACK_PROVIDER", "")
    gateway_timeout_seconds: float = float(
        os.getenv("GATEWAY_TIMEOUT_SECONDS", "30")
    )

    def model_map(self) -> dict[str, str]:
        """Parse GATEWAY_MODEL_MAP safely (bad config degrades to no routes)."""
        try:
            data = json.loads(self.gateway_model_map_json)
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except (TypeError, ValueError):
            pass
        return {}

    def provider_names(self) -> tuple[str, ...]:
        """Default provider is Groq; fall back to the local mock when no key is set."""
        if self.groq_api_key:
            names = ["groq"]
        else:
            names = ["mock"]
        fallback = self.gateway_fallback_provider.strip()
        if fallback and fallback not in names:
            names.append(fallback)
        return tuple(names)


def get_settings() -> Settings:
    return Settings()
