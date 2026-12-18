"""Gateway client authentication.

Clients authenticate with either:

    Authorization: Bearer <api-key>
    X-API-Key: <api-key>

Only a stable hash of the key is kept as the principal id. That id is used for
rate limiting and logs, so raw secrets never leak into Redis keys or responses.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

from fastapi import Request

from .errors import AuthError


@dataclass(frozen=True)
class Principal:
    id: str
    label: str
    anonymous: bool = False


class GatewayAuth:
    def __init__(self, api_keys: Sequence[str]) -> None:
        self._known = {self.fingerprint(key) for key in api_keys if key}

    @staticmethod
    def fingerprint(api_key: str) -> str:
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]

    def authenticate(
        self, authorization: str | None, x_api_key: str | None
    ) -> Principal:
        token: str | None = None
        if authorization:
            scheme, _, value = authorization.partition(" ")
            if scheme.lower() == "bearer":
                token = value.strip()
        if not token and x_api_key:
            token = x_api_key.strip()

        if not token:
            if self._known:
                raise AuthError("Missing API key. Use Authorization: Bearer <key>.")
            # Dev mode: no keys configured, so requests are anonymous.
            return Principal("anonymous", "anonymous", anonymous=True)

        principal_id = self.fingerprint(token)
        if self._known and principal_id not in self._known:
            raise AuthError("Invalid API key.")
        return Principal(principal_id, f"key-{principal_id[:8]}")


def require_principal(request: Request) -> Principal:
    """FastAPI dependency returning the identity resolved by the lifecycle middleware."""
    principal = getattr(request.state, "principal", None)
    if principal is None:
        raise AuthError("Request was not authenticated.")
    return principal
