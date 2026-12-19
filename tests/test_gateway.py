"""End-to-end tests for the AI gateway layer.

These tests use fakeredis for the shared rate-limit state and httpx's
MockTransport for Groq, so they need neither Redis nor network/credentials.
"""

import asyncio
import json

import fakeredis
import httpx
import pytest
from dataclasses import replace
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.gateway import Gateway, GatewayAuth, GroqProvider, MockProvider, UpstreamError
from app.gateway.routing import Route, Router
from app.main import app
from app.rate_limiters import RedisFixedWindowLimiter

API_KEY = "sk-test-123"
AUTH = {"Authorization": f"Bearer {API_KEY}"}


class LuaCapableFakeRedis(fakeredis.FakeRedis):
    """Minimal EVAL support for the fixed-window limiter's two Lua scripts.

    fakeredis has no Lua engine by default, so tests implement the same atomic
    read/increment/TTL logic in Python. This keeps gateway tests hermetic.
    """

    def eval(self, script, numkeys, *keys_and_args):
        key = keys_and_args[0]
        if "DEL" in script:
            return 1 if self.delete(key) else 0

        limit = int(keys_and_args[1])
        window_ms = int(keys_and_args[2])
        cost = int(keys_and_args[3])
        current = int(self.get(key) or 0)
        next_count = current + cost

        if next_count <= limit:
            new_count = self.incrby(key, cost)
            if new_count == cost or self.pttl(key) < 0:
                self.pexpire(key, window_ms)
            ttl = self.pttl(key)
            return [1, limit - new_count, max(ttl, window_ms if ttl < 0 else ttl), new_count]

        ttl = self.pttl(key)
        if ttl < 0:
            ttl = window_ms
        return [0, max(0, limit - current), ttl, current]


@pytest.fixture()
def client():
    settings = replace(
        get_settings(),
        gateway_api_keys=(API_KEY,),
        groq_api_key="",  # force offline mock provider even if env has a key
        groq_models=("llama-3.3-70b-versatile", "llama-3.1-8b-instant"),
        gateway_model_map_json='{"fast": "llama-3.1-8b-instant"}',
        default_limit=100,
    )
    redis_client = LuaCapableFakeRedis(decode_responses=True)
    app.state.settings = settings
    app.state.redis = redis_client
    app.state.limiter = RedisFixedWindowLimiter(
        redis_client,
        limit=settings.default_limit,
        window_seconds=60,
        prefix="test:gateway",
    )
    app.state.auth = GatewayAuth(settings.gateway_api_keys)
    app.state.gateway = Gateway(settings)
    # No context manager: lifespan would overwrite the state set above.
    return TestClient(app, raise_server_exceptions=False)


def test_auth_is_required_for_gateway(client):
    unauthenticated = client.get("/v1/models")
    assert unauthenticated.status_code == 401
    assert unauthenticated.json()["error"]["code"] == "invalid_api_key"
    assert unauthenticated.headers["WWW-Authenticate"] == "Bearer"

    bad_key = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
    assert bad_key.status_code == 401

    ok = client.get("/v1/models", headers=AUTH)
    assert ok.status_code == 200


def test_x_api_key_also_works(client):
    response = client.get("/v1/models", headers={"X-API-Key": API_KEY})
    assert response.status_code == 200


def test_reset_header_reports_window_on_allowed_request(client):
    """X-RateLimit-Reset-After must not be 0 just because the request was allowed."""
    response = client.get("/v1/models", headers=AUTH)
    assert response.status_code == 200
    assert "Retry-After" not in response.headers
    reset_after = int(response.headers["X-RateLimit-Reset-After"])
    assert 1 <= reset_after <= 60


def test_models_lists_public_aliases_and_upstreams(client):
    response = client.get("/v1/models", headers=AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    models = {item["id"]: item for item in data["data"]}
    assert set(models) == {
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "fast",
    }
    assert models["fast"]["owned_by"] == "mock"  # dev mode: no GROQ_API_KEY


def test_chat_completion_is_openai_compatible_and_routed(client):
    response = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={
            "model": "fast",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "fast"  # client-facing alias, not upstream model
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"] == "[mock:llama-3.1-8b-instant] hello"
    assert body["usage"]["total_tokens"] > 0
    assert body["request_id"]
    assert response.headers["X-Gateway-Provider"] == "mock"
    assert response.headers["X-Gateway-Model"] == "fast"
    assert response.headers["X-Request-Id"]
    assert response.headers["X-RateLimit-Remaining"] == "99"


def test_unknown_model_returns_openai_style_404(client):
    response = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_streaming_and_invalid_payload_are_client_errors(client):
    streamed = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert streamed.status_code == 400
    assert streamed.json()["error"]["code"] == "invalid_request"

    invalid = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "fast", "messages": []},
    )
    assert invalid.status_code == 400
    assert invalid.json()["error"]["type"] == "invalid_request_error"


def test_rate_limit_is_keyed_by_authenticated_principal(client):
    client.app.state.limiter.limit = 2
    payload = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", headers=AUTH, json=payload).status_code == 200
    assert client.post("/v1/chat/completions", headers=AUTH, json=payload).status_code == 200

    limited = client.post("/v1/chat/completions", headers=AUTH, json=payload)
    assert limited.status_code == 429
    body = limited.json()
    assert body["error"]["code"] == "rate_limit_exceeded"
    assert body["error"]["type"] == "rate_limit_error"
    assert limited.headers["Retry-After"]
    assert limited.headers["X-RateLimit-Remaining"] == "0"
    # The key is a hash of the API key, never the secret itself.
    assert API_KEY not in body["key"]


def test_routing_handles_groq_model_ids_with_slashes():
    router = Router(
        models=(),
        model_map={
            "fast": "openai/gpt-oss-20b",
            "shadow": "mock/openai/gpt-oss-20b",
        },
        default_provider="groq",
        providers=("groq", "mock"),
    )
    assert router.resolve("fast") == Route("fast", "groq", "openai/gpt-oss-20b")
    assert router.resolve("shadow") == Route("shadow", "mock", "openai/gpt-oss-20b")


def test_health_bypasses_auth_and_quota(client):
    client.app.state.limiter.limit = 0  # would break if health consumed quota
    response = client.get("/health")
    assert response.status_code == 200
    assert "gateway" in response.json()


def test_groq_provider_sends_openai_compatible_request(client):
    seen = {}

    def upstream(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-groq-1",
                "object": "chat.completion",
                "created": 123,
                "model": seen["body"]["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "from groq"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            },
        )

    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(upstream),
        base_url="https://api.groq.com/openai/v1",
    )
    settings = replace(client.app.state.settings, groq_api_key="gsk-test", gateway_api_keys=())
    provider = GroqProvider(
        "gsk-test", "https://api.groq.com/openai/v1", client=http_client
    )
    client.app.state.gateway = Gateway(
        settings, providers={"groq": provider}, router=Router(
            settings.groq_models, settings.model_map(), default_provider="groq"
        )
    )

    response = client.post(
        "/v1/chat/completions",
        headers={"X-API-Key": API_KEY},
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert seen["url"].endswith("/openai/v1/chat/completions")
    assert seen["authorization"] == "Bearer gsk-test"
    assert seen["body"]["model"] == "llama-3.1-8b-instant"
    assert response.json()["model"] == "fast"
    assert response.json()["choices"][0]["message"]["content"] == "from groq"
    assert response.headers["X-Gateway-Provider"] == "groq"
    asyncio.run(client.app.state.gateway.aclose())


def test_fallback_provider_is_used_on_retryable_upstream_error(client):
    class FailingGroq:
        name = "groq"

        async def chat_completions(self, payload):
            raise UpstreamError("groq is down", provider="groq", retryable=True)

        async def list_models(self):
            return []

    settings = replace(
        client.app.state.settings,
        groq_api_key="gsk-test",
        gateway_fallback_provider="mock",
    )
    client.app.state.gateway = Gateway(
        settings,
        providers={
            "groq": FailingGroq(),
            "mock": MockProvider(models=settings.groq_models),
        },
    )

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert response.headers["X-Gateway-Provider"] == "mock"


def test_upstream_429_is_forwarded_to_client(client):
    class RateLimitedGroq:
        name = "groq"

        async def chat_completions(self, payload):
            raise UpstreamError(
                "upstream quota exhausted", status_code=429, provider="groq"
            )

        async def list_models(self):
            return []

    settings = replace(client.app.state.settings, groq_api_key="gsk-test")
    client.app.state.gateway = Gateway(settings, providers={"groq": RateLimitedGroq()})

    response = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 429
    assert response.json()["error"]["type"] == "upstream_error"
    assert response.headers["Retry-After"] == "1"
