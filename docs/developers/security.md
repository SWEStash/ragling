# Security

How Ragling protects itself, for people who review it, change it or put it in production. To choose
how users log in, see [authentication](../authentication.md); for what is stored and sent, see
[data and privacy](../privacy.md); to report a vulnerability, see
[SECURITY.md](../../SECURITY.md).

## 1. Overview

Ragling is a backend. It leaves logging people in to your identity provider or to your own
backend, and it expects a TLS proxy in front of it. Three kinds of caller exist: people, a
trusted backend acting for them, and whoever manages the content. Each has its own
credential.

---

## 2. Authentication

The code is in `rag_api/auth/`, with one module per value of `AUTH_PROVIDER`, and in
`rag_api/dependencies.py`.

- **Tokens from an identity provider** (`oidc`). Accepted algorithms: RS, PS and ES (256, 384,
  512) and EdDSA, never HS256, so a public key cannot be used as a secret. `exp`, `iss`, `aud` and the
  user claim are required, with 30 seconds of tolerance.
- **Keys** are fetched when the first token arrives, and again every hour or when an unknown key
  appears, at most once every 30 seconds. If the provider is down, the known keys stay in
  use. With none yet, the answer is `503`.
- **Tokens signed by your backend** (`shared_secret`). HS256 only. `exp` and `sub` are required.
- **Static keys**, `M2M_API_KEYS` and `TRUSTED_SERVICE_KEY`, are compared in constant time.
- **Refusals** get a `401`. The reason is in the log, not in the answer.
- **Document endpoints** check the credentials before reading the request body
  (`KeyBeforeBodyRoute`), so nobody can fill the disk with uploads that end in a `401`.
- **The `name` claim** is stored once as a memory. It becomes part of the prompt, so it is cut to
  one line of 100 characters.
- **`OVERRIDE_AUTH_DISABLED`** turns all this off and answers as the user `dev-user`. It also turns
  off the rate limits. It only works when `ENV` is `development` or `testing`.

---

## 3. Authorization

Authorization is enforced at the resource level, not at the route level.

All conversation and response endpoints verify `conv.user_id == current_user.id` before
returning data. Mismatches return `403 Forbidden`. This includes continuing a conversation
through `conversation_id`. Feedback on a message of someone else's conversation returns `404 Not
Found`.

Memory endpoints are namespaced by user: the LangGraph store namespace is
`("memory", user.id)`, so users cannot read or modify each other's memories.

M2M endpoints (documents, indexing) have no ownership concept — they operate globally on
shared resources (indexing queue, vector store). Access is gated solely by the API key.

---

## 4. Rate Limiting

### 4.1 Design

Rate limiting is implemented using the `limits` library (`FixedWindowRateLimiter`). The
`RateLimiterService` class lives in `rag_api/services/rate_limit.py` and is initialized
during application startup (`lifespan()` in `rag_api/dependencies.py`), stored in
`app.state.rate_limiter`.

Storage is in-process by default (`MemoryStorage`). A Redis backend can be configured via
`RATE_LIMIT_STORAGE_URI` for multi-worker or multi-instance deployments.

Exceeded limits return `429 Too Many Requests` with a `Retry-After` header indicating the
number of seconds until the current window resets.

### 4.2 Tiers

Two tiers are enforced. They are applied as FastAPI dependencies injected via the
`dependencies=[...]` parameter on individual route decorators.

| Tier | Endpoints | Rate limit key | Defaults |
|---|---|---|---|
| **LLM Generation** | `POST /chat/responses/`, `POST /chat/responses/stream` | `user.id` | 5 req/min · 50 req/day |
| **M2M / Internal** | All `/indexing/*`, all `/documents/*` | SHA-256(api_key)[:16], or the owner of the token | 100 req/min |

The M2M key stored in the rate limiter is the first 16 hex characters of the SHA-256 hash
of the raw API key. The raw key never reaches the storage layer.

### 4.3 Why only two tiers

Conversations, memory and feedback only read or write a few rows of the caller's own data, so
they are not limited here. If browsers call the API directly, limit them in your proxy, which
can also stop callers without a valid token.

The two tiers that are enforced address the two meaningful abuse vectors:

- **LLM cost runaway** — a bug in a consumer service or a user hammering the frontend could
  trigger unbounded LLM calls, each costing money and latency. The per-minute + per-day
  dual limit bounds both burst and sustained abuse.
- **M2M flood** — a client in a loop could queue endless indexing jobs, each costing money.

### 4.4 Fixed-Window Trade-off

Fixed windows are O(1) per check and compatible with Redis atomic operations. The trade-off
is that a user can produce up to 2× the per-minute limit across a window boundary (exhaust
the tail of one window, then immediately exhaust the head of the next). Given the
conservative defaults, this is acceptable.

The settings are in [the settings page](../configuration.md#limits).

---

## 5. Input Validation and Content Security

Request bodies are validated by Pydantic models at the FastAPI layer before any handler
code runs.

`VECTORSTORE_COLLECTION_NAME` is validated against `^[a-zA-Z_][a-zA-Z0-9_]*$` before the
value is used in a raw SQL `FROM` clause (BM25 sparse retrieval). This prevents SQL
injection via a misconfigured collection name.

The indexing pipeline enforces explicit resource limits when downloading and processing
external documents, see [Loading URLs safely](indexing.md#6-loading-urls-safely). Uploaded
files are stored under random names, and client file names are never used in a path.

Only uploads have a size limit inside the service. Set a request body limit in the proxy.

Indexed text reaches the model, so a document can contain instructions meant for it. The
prompts tell the model to treat documents as information, which reduces the risk but does
not remove it. Index only content you trust.

---

## 6. CORS and Infrastructure

CORS is configured via `BACKEND_CORS_ORIGINS` (comma-separated list of origins, each
validated as a URL at startup). The middleware runs with `allow_credentials=False`
because all auth uses bearer tokens (`Authorization`, `X-API-Key`, `X-Service-Key`)
and never cookies — credentialed CORS would only matter for cookie-based auth.

Two extra rules are enforced by the config validator:

- `*` is rejected in **all** environments — origins must be listed explicitly.
- In production, every origin must use `https://`; the service refuses to start
  otherwise. An empty list is allowed and is the strictest setting (no cross-origin
  browser access) — the right choice when the API is only called by other servers.

OpenAPI documentation endpoints (`/docs`, `/redoc`, `/openapi.json`) are only available
when `ENV` is `development` or `testing`. Any other value counts as production.

The `X-Process-Time` response header exposes the wall-clock duration of each request in
seconds. Remove it in your proxy if you do not want to reveal how long requests take.

---

## 7. Pre-Production Checklist

Before deploying to production, verify the following:

- With `AUTH_PROVIDER=oidc`: tokens issued for another app of the same provider are refused
  (try one), and `AUTH_CONTENT_SCOPE`, if set, is only granted to those who manage content.
- With `AUTH_PROVIDER=shared_secret`: `ASSISTANT_JWT_SECRET` is a strong random secret (≥ 32
  bytes). Compromise of this secret allows any party to mint valid user tokens — treat it as a
  root credential.
- `M2M_API_KEYS` uses one key per caller (website, scripts, etc.) rather than a single
  shared key. Separate keys allow individual revocation without rotating everything.
- `TRUSTED_SERVICE_KEY` is rotated or removed if that integration is
  discontinued.
- `OVERRIDE_AUTH_DISABLED` is unset (or explicitly `False`) in production. The application
  enforces this, but the environment should not rely on that guard alone.
- `BACKEND_CORS_ORIGINS` is empty (server-to-server only) or lists specific frontend
  origins, every entry using `https://`, with `*` absent. The config validator enforces
  this in production.
- `RATE_LIMIT_STORAGE_URI` is set to a Redis URI if running with multiple Uvicorn workers
  or multiple instances. In-memory storage gives each worker an independent counter,
  effectively multiplying all limits by the worker count.
- `RATE_LIMIT_ENABLED` is `True`. Setting it to `False` should only happen in controlled
  environments (integration test suites, isolated local development).

---

## 8. Known Limitations

**HS256 is symmetric.** Any party that obtains `ASSISTANT_JWT_SECRET` can mint valid user
tokens. `AUTH_PROVIDER=oidc` does not have this problem.

**Tokens cannot be revoked one by one.** They work until they expire.

**M2M keys are unscoped.** All API keys in `M2M_API_KEYS` grant identical permissions.
There is no way to restrict a key to a subset of M2M endpoints (e.g., read-only access to
the indexing queue).

**No key expiration or rotation mechanism.** M2M API keys and the trusted service key are
static. Rotation requires updating the environment variable and restarting the service.
Scripts can use expiring tokens instead ([managing content](../authentication.md#managing-content)).

**In-memory rate limit counters reset on restart.** With `MemoryStorage`, a process restart
clears all counters. This is a minor window for abuse immediately after a restart. Redis
storage eliminates this gap.
