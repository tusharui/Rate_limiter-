"""OpenAI-compatible request schemas.

Unknown fields are preserved (``extra='allow'``) and forwarded to the provider,
so client SDKs can send provider-specific options without the gateway dropping
them. Responses are plain dicts to stay byte-compatible with OpenAI/Groq.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | None = None
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    stop: str | list[str] | None = None
    user: str | None = None

    def to_provider_payload(self) -> dict[str, Any]:
        """Serialize for the upstream, omitting unset optional fields."""
        return self.model_dump(exclude_none=True, mode="json")
