"""AI gateway layer.

This package turns the rate-limiting service into an AI gateway:

- OpenAI-compatible request/response shapes (`/v1/chat/completions`, `/v1/models`)
- Pluggable model providers (Groq's OpenAI-compatible REST API by default)
- Provider routing from public model aliases to upstream models/providers
- Client authentication (API keys) that feeds the rate-limit identity
- A single request/response lifecycle (auth -> quota -> route -> upstream -> response)
"""

from .auth import AuthError, GatewayAuth, Principal
from .errors import UpstreamError
from .providers import GroqProvider, MockProvider, Provider
from .routing import Route, Router, UnknownModelError
from .service import Gateway
from .schemas import ChatCompletionRequest, ChatMessage

__all__ = [
    "AuthError",
    "GatewayAuth",
    "Principal",
    "GroqProvider",
    "MockProvider",
    "Provider",
    "UpstreamError",
    "Route",
    "Router",
    "UnknownModelError",
    "Gateway",
    "ChatCompletionRequest",
    "ChatMessage",
]
