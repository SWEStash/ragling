# Developer Guide: Security

## 1. Overview

Ragling is a backend. It trusts the services that call it to authenticate their own users,
and it expects a TLS proxy in front of it. Three kinds of caller exist: your frontend or
gateway acting for a user, a trusted backend acting for a user, and machines that manage
content. Each has its own credential.

---

## 2. Authentication

Enforced in `rag_api/dependencies.py`, with helpers in `rag_api/services/auth.py`.

### 2.1 User JWT

- **Header**: `Authorization: Bearer <token>`
- **Algorithm**: HS256, signed with `ASSISTANT_JWT_SECRET`
- **Required claims**: `sub` (your user id) and `exp`
- **Optional claim**: `name`. Stored once as a memory so the assistant can use it; cut to
  one line of 100 characters because it becomes part of the prompt
- `401` when expired or invalid, `500` when the secret is not configured

### 2.2 Trusted service key

For a backend that identifies users itself, such as a chat bot.

- **Headers**: `X-Service-Key` and `X-User-Id` (any string up to 255 characters)
- **Secret**: `TRUSTED_SERVICE_KEY`, compared in constant time
- Whoever holds this key can act as any user. Leave it unset if you do not need it

### 2.3 Machine-to-Machine API Keys

Machines that manage content authenticate with static API keys.

- **Header**: `X-API-Key: <key>`
- **Config**: `M2M_API_KEYS` — comma-separated list of accepted keys
- **Validation**: constant-time comparison against each key in the list
- **Implementation**: `require_api_key()` in `rag_api/dependencies.py`
- No key scoping — all M2M keys grant identical access to all M2M endpoints
- Raises `401 Unauthorized` if the header is missing or the key is not in the list
- Raises `500 Internal Server Error` if `M2M_API_KEYS` is not configured
- The document endpoints check the key before reading the request body

### 2.4 User Identity and Lazy Creation

When a user authenticates for the first time (regardless of mechanism), a `User` row is
inserted into the database with the resolved `external_id`. Subsequent requests reuse the
same row.

- Internal `user.id` (UUID) is used for all ownership checks
- `user.external_id` is the `sub` claim or the `X-User-Id` value, exactly as received. Use
  one id scheme across both, or the same person becomes two users

### 2.5 Development Mode Bypass

Setting `OVERRIDE_AUTH_DISABLED=True` (via environment variable or `.env`) disables all
authentication and returns a fixed `"dev-user"` identity. This bypass is only active when
`ENV` is `development` or `testing` — the computed field `AUTH_DISABLED` is always `False` in production
regardless of the override.

Rate limiting is also disabled for user and M2M tiers when `AUTH_DISABLED=True`, since no
real credentials are present.

---

## 3. Authorization

Authorization is enforced at the resource level, not at the route level.

All conversation and response endpoints verify `conv.user_id == current_user.id` before
returning data. Mismatches return `403 Forbidden`. This includes
continuing a conversation through `conversation_id`. Feedback on a message of someone
else's conversation returns `404 Not Found`.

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
| **M2M / Internal** | All `/indexing/*`, all `/documents/*` | SHA-256(api_key)[:16] | 100 req/min |

The M2M key stored in the rate limiter is the first 16 hex characters of the SHA-256 hash
of the raw API key. The raw key never reaches the storage layer.

### 4.3 Why Only Two Tiers

This API is internal and its consumers are secured services accessed only by authenticated
users. Rate limiting conversations, memory, or feedback endpoints would add overhead (~5 µs
per request for an in-memory counter check) with negligible security benefit at this threat
level — those endpoints are never called by untrusted callers and carry no significant
per-request cost.

The two tiers that are enforced address the two meaningful abuse vectors:

- **LLM cost runaway** — a bug in a consumer service or a user hammering the frontend could
  trigger unbounded LLM calls, each costing money and latency. The per-minute + per-day
  dual limit bounds both burst and sustained abuse.
- **M2M flood** — a client in a loop could queue endless indexing jobs, each costing money.

If the threat model changes (e.g., the API is exposed more broadly), rate limiting should
be extended to read and write endpoints as well.

### 4.4 Fixed-Window Trade-off

Fixed windows are O(1) per check and compatible with Redis atomic operations. The trade-off
is that a user can produce up to 2× the per-minute limit across a window boundary (exhaust
the tail of one window, then immediately exhaust the head of the next). Given the
conservative defaults and the internal deployment context, this is acceptable.

### 4.5 Configuration

| Variable | Default | Purpose |
|---|---|---|
| `RATE_LIMIT_ENABLED` | `True` | Master switch; set to `False` to disable globally |
| `RATE_LIMIT_STORAGE_URI` | `"memory://"` | Storage backend URI (`memory://` or `redis://host:6379/0`) |
| `RATE_LIMIT_LLM_PER_MINUTE` | `5` | LLM tier burst cap per user per minute |
| `RATE_LIMIT_LLM_PER_DAY` | `50` | LLM tier sustained cap per user per day |
| `RATE_LIMIT_M2M_PER_MINUTE` | `100` | M2M tier cap per hashed API key per minute |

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
seconds. This is acceptable for internal use. If the API is ever exposed more broadly,
this header should be removed to avoid leaking timing information.

---

## 7. Pre-Production Checklist

Before deploying to production, verify the following:

- `ASSISTANT_JWT_SECRET` is a strong random secret (≥ 32 bytes). Compromise of this
  secret allows any party to mint valid user tokens — treat it as a root credential.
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
tokens. If the gateway ever becomes a third-party service or the secret is shared with
untrusted parties, migrating to RS256 (asymmetric) would reduce the blast radius of a
compromise.

**M2M keys are unscoped.** All API keys in `M2M_API_KEYS` grant identical permissions.
There is no way to restrict a key to a subset of M2M endpoints (e.g., read-only access to
the indexing queue).

**No key expiration or rotation mechanism.** M2M API keys and the trusted service key are
static. Key rotation requires updating the environment variable and restarting the service.

**In-memory rate limit counters reset on restart.** With `MemoryStorage`, a process restart
clears all counters. This is a minor window for abuse immediately after a restart. Redis
storage eliminates this gap.
