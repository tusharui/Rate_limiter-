# AI Gateway + Distributed Rate Limiter

A small FastAPI service that sits between clients and **Groq** and exposes an
OpenAI-compatible API. Rate limits are stored in Redis, so they hold across
horizontally scaled gateway instances.

## What an AI gateway does

An AI gateway is a single, controlled entry point for every LLM request. Instead
of giving every application direct access to a provider, the gateway owns the
cross-cutting concerns:

- **Authentication & tenancy** – identifies who is calling and maps them to a quota.
- **Rate limiting & cost control** – enforces shared limits before spending tokens.
- **Provider abstraction** – clients call one stable API even if the upstream changes.
- **Routing & fallbacks** – maps friendly model names to concrete provider models.
- **Observability** – request ids, headers, and consistent error shapes.
- **Lifecycle management** – validates, dispatches, normalizes, and returns responses.

This service implements all of the above on top of the existing Redis-backed
fixed-window limiter.

## OpenAI-compatible APIs

Clients use the same shapes as the OpenAI API (which Groq also follows), so
official SDKs and common tooling work with a base URL change:

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/models` | List the models available through the gateway |
| `POST /v1/chat/completions` | Create a chat completion |

Point an OpenAI client at `http://localhost:8000/v1` with any API key you
configured in `GATEWAY_API_KEYS`. Streaming (`stream: true`) is explicitly
rejected with a `400` rather than silently ignored.

Responses keep the OpenAI shape (`id`, `object`, `created`, `model`, `choices`,
`usage`) plus a `request_id` for tracing.

## Model providers

A provider is any adapter that can answer `/chat/completions`:

- `GroqProvider` – calls Groq's OpenAI-compatible REST API at
  `https://api.groq.com/openai/v1` using `Authorization: Bearer <GROQ_API_KEY>`.
- `MockProvider` – deterministic offline provider used for local development,
  tests, and as a fallback when Groq is down.

A real Groq key is discovered from `GROQ_API_KEY`. If it is absent, the gateway
automatically uses `MockProvider`, so the app still runs without credentials.

## Provider routing

Routing is configured with two environment variables:

- `GROQ_MODELS` – comma-separated upstream model ids exposed by the gateway.
- `GATEWAY_MODEL_MAP` – JSON object mapping a public alias to an upstream model.

```bash
GROQ_MODELS="openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b"
GATEWAY_MODEL_MAP='{"fast": "openai/gpt-oss-20b", "smart": "openai/gpt-oss-120b"}'
```

A map value may also force a provider with `provider/model`, e.g.
`"mock/openai/gpt-oss-20b"`. Because Groq model ids contain `/` (for example
`openai/gpt-oss-20b`), a prefix is only interpreted as a provider when it matches
a configured provider name.

The client always sees the alias in `model`; the router substitutes the upstream
model right before dispatch. Set `GATEWAY_FALLBACK_PROVIDER=mock` to retry a
retryable upstream failure on the fallback provider.

## Authentication

Gateway clients must send either:

```http
Authorization: Bearer <GATEWAY_API_KEY>
X-API-Key: <GATEWAY_API_KEY>
```

Accepted keys come from `GATEWAY_API_KEYS` (comma-separated). Only a SHA-256
fingerprint is used as the principal id, so raw keys never appear in Redis keys,
logs, or responses. Authentication runs **before** rate limiting, so invalid keys
do not consume quota. With no keys configured the gateway runs in anonymous dev
mode.

## Request and response lifecycle

Every request passes through `gateway_lifecycle_middleware`:

1. **Skip observability routes** – `/health`, `/docs`, `/openapi.json`, `/redoc`.
2. **Correlate** – assign `X-Request-Id`.
3. **Authenticate** – resolve a `Principal` or return `401`.
4. **Rate limit** – atomically increment a Redis fixed-window counter for that
   principal; return `429` with `Retry-After` when over quota.
5. **Route** – resolve the requested model to a provider + upstream model.
6. **Dispatch** – call the provider; retry on the fallback provider when allowed.
7. **Normalize** – return an OpenAI-shaped response and attach provider headers.

Response headers: `X-Request-Id`, `X-Gateway-Instance`, `X-Gateway-Principal`,
`X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset-After`, and on
completions `X-Gateway-Provider` / `X-Gateway-Model`. `X-RateLimit-Reset-After`
reports when the current window refreshes on **every** response, including allowed
ones; `Retry-After` appears only on a `429`.

Errors follow the OpenAI convention:

```json
{"error": {"message": "...", "type": "...", "code": "...", "request_id": "..."}}
```

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env   # then edit it
uvicorn app.main:app --reload --port 8000
```

Redis must be reachable at `REDIS_URL` (default `redis://localhost:6379/0`).
Run extra instances on other ports with different `INSTANCE_ID` values to see
the shared Redis counter enforcing one global limit.

### Example

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer local-test-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "fast",
    "messages": [{"role": "user", "content": "Reply with just OK"}],
    "max_tokens": 64
  }'
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `REDIS_URL` | `redis://localhost:6379/0` | Shared rate-limit state |
| `REDIS_PREFIX` | `rate_limit` | Redis key prefix |
| `RATE_LIMIT` | `10` | Requests per window per principal |
| `RATE_WINDOW_SECONDS` | `60` | Fixed-window size |
| `INSTANCE_ID` | hostname | Identifies the serving process |
| `GATEWAY_API_KEYS` | empty (dev mode) | Accepted client API keys |
| `GROQ_API_KEY` | empty | Groq credential; empty selects mock provider |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Groq API base URL |
| `GROQ_MODELS` | current chat models | Upstream models exposed by the gateway |
| `GATEWAY_MODEL_MAP` | `fast` / `smart` aliases | Alias routing rules |
| `GATEWAY_FALLBACK_PROVIDER` | empty | Optional fallback provider |
| `GATEWAY_TIMEOUT_SECONDS` | `30` | Upstream HTTP timeout |

## Tests

```bash
pytest -q
```

Gateway tests use fakeredis with a small EVAL shim and an httpx mock transport,
so they need no Redis, network, or real Groq key. The original limiter tests
still exercise a real Redis when one is available (and skip otherwise).
