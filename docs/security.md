# Developer Guide: Security

## 1. Overview

This API is deployed within a private network and is not directly exposed to the internet.
Consumer services (web frontend, trusted service) are the public-facing layer and are
responsible for their own authentication with end users. The API trusts those services as
authenticated intermediaries.

Three distinct caller identities drive the authentication model: browser users routed through
the frontend gateway, the trusted service, and machine-to-machine (M2M) services such as
CMS and internal tooling. Each identity uses a different mechanism described below.

---

## 2. Authentication

All authentication is enforced in `rag_api/dependencies.py`. The relevant service
functions live in `rag_api/services/auth.py`.

### 2.1 User JWT — frontend Gateway

Browser users are authenticated via a short-lived JSON Web Token minted by the frontend
gateway and signed with a shared secret.

- **Header**: `Authorization: Bearer <token>`
- **Algorithm**: HS256 (HMAC-SHA256)
- **Secret**: `ASSISTANT_JWT_SECRET`
- **Required claims**: `exp` (expiration), `sub` (CMS user ID)
- **Implementation**: `validate_internal_jwt()` in `rag_api/services/auth.py`
- Raises `401 Unauthorized` on expiry or invalid signature
- Raises `500 Internal Server Error` if `ASSISTANT_JWT_SECRET` is not configured

### 2.2 Service Key

The Trusted service authenticates with a pre-shared service key. The user identity is provided
as a separate header because the bot acts on behalf of a specific user.

- **Headers**: `X-Service-Key: <key>` and `X-User-Id: <user_id>`
- **Secret**: `TRUSTED_SERVICE_KEY` (single key, no rotation mechanism)
- **Validation**: constant-time HMAC comparison (`hmac.compare_digest`)
- `X-User-Id` must be a non-empty numeric string (CMS user IDs are integers);
  non-numeric values including path-traversal sequences are rejected
- Raises `400 Bad Request` if `X-User-Id` is missing or not numeric
- Raises `401 Unauthorized` if the key does not match
- Raises `500 Internal Server Error` if `TRUSTED_SERVICE_KEY` is not configured

### 2.3 Machine-to-Machine API Keys

Automated services (CMS webhooks, admin tooling) authenticate with static API keys.

- **Header**: `X-API-Key: <key>`
- **Config**: `M2M_API_KEYS` — comma-separated list of accepted keys
- **Validation**: constant-time comparison against each key in the list
- **Implementation**: `require_api_key()` in `rag_api/dependencies.py`
- No key scoping — all M2M keys grant identical access to all M2M endpoints
- Raises `401 Unauthorized` if the header is missing or the key is not in the list
- Raises `500 Internal Server Error` if `M2M_API_KEYS` is not configured

### 2.4 User Identity and Lazy Creation

When a user authenticates for the first time (regardless of mechanism), a `User` row is
inserted into the database with the resolved `external_id`. Subsequent requests reuse the
same row.

- Internal `user.id` (UUID) is used for all ownership checks
- `user.external_id` is the CMS user ID (JWT path) or the `X-User-Id` value (Service
  path)
- At first authentication the user's display name is fetched from the CMS API and
  stored in the LangGraph memory store; this is non-fatal and logged on failure

### 2.5 CMS Webhook Signature

The CMS webhook endpoint (`POST /api/v1/indexing/webhook`) is gated by **two**
checks: the M2M `X-API-Key` (§2.3) **and** an HMAC-SHA256 signature over the raw
request body.

- **Header**: `X-CMS-Signature: <hex digest>`
- **Algorithm**: HMAC-SHA256 of the raw JSON body, keyed by `CMS_WEBHOOK_SECRET`
- **Validation**: constant-time comparison (`hmac.compare_digest`) via
  `validate_webhook_signature()` in `rag_api/services/auth.py`
- **Dependency**: `require_cms_signature()` in `rag_api/dependencies.py`
- **In production** (`ENV=production`): `CMS_WEBHOOK_SECRET` is required; the
  service refuses to start without it. Missing or mismatched signature → `401`.
- **Outside production**: enforced only when `CMS_WEBHOOK_SECRET` is set;
  otherwise a startup warning is logged and the check is skipped (so existing
  dev workflows keep working through the cutover).
- **Bypassed** when `AUTH_DISABLED=True`.

The CMS side signs payloads from a `content` lifecycle hook
(`lifecycles`)
— there is no admin-UI webhook to configure.

### 2.6 Development Mode Bypass

Setting `OVERRIDE_AUTH_DISABLED=True` (via environment variable or `.env`) disables all
authentication and returns a fixed `"dev-user"` identity. This bypass is only active when
`ENV != "production"` — the computed field `AUTH_DISABLED` is always `False` in production
regardless of the override.

Rate limiting is also disabled for user and M2M tiers when `AUTH_DISABLED=True`, since no
real credentials are present.

---

## 3. Authorization

Authorization is enforced at the resource level, not at the route level.

All conversation and response endpoints verify `conv.user_id == current_user.id` before
returning data. Mismatches return `403 Forbidden`. This check is performed by
`_get_owned_conversation()` in `rag_api/dependencies.py`.

Memory endpoints are namespaced by user: the LangGraph store namespace is
`("memory", user.id)`, so users cannot read or modify each other's memories.

M2M endpoints (indexing, contents) have no ownership concept — they operate globally on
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
| **M2M / Internal** | All `/indexing/*`, all `/contents/*` | SHA-256(api_key)[:16] | 100 req/min |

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
- **M2M flood** — a misconfigured CMS webhook could fire rapidly, queueing excessive
  indexing jobs. The per-minute cap bounds throughput without blocking normal webhook bursts.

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
external documents:

| Variable | Default | Purpose |
|---|---|---|
| `INDEXING_MAX_DOWNLOAD_BYTES` | 200 MB | Maximum compressed download size |
| `INDEXING_MAX_DECOMPRESSED_BYTES` | 500 MB | Maximum decompressed content size |
| `INDEXING_MAX_ARCHIVE_MEMBERS` | 200 | Maximum files extracted from an archive |
| `INDEXING_ALLOWED_URL_SCHEMES` | `["http", "https"]` | Allowlist for indexable URL schemes |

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
  browser access) — the right choice when the API is only called server-to-server.

OpenAPI documentation endpoints (`/docs`, `/redoc`, `/openapi.json`) are disabled when
`ENV=production` (`IS_PRODUCTION=True`). They are only accessible in development.

The `X-Process-Time` response header exposes the wall-clock duration of each request in
seconds. This is acceptable for internal use. If the API is ever exposed more broadly,
this header should be removed to avoid leaking timing information.

---

## 7. Pre-Production Checklist

Before deploying to production, verify the following:

- `ASSISTANT_JWT_SECRET` is a strong random secret (≥ 32 bytes). Compromise of this
  secret allows any party to mint valid user tokens — treat it as a root credential.
- `M2M_API_KEYS` uses one key per caller (CMS, CI tooling, etc.) rather than a single
  shared key. Separate keys allow individual revocation without rotating everything.
- `TRUSTED_SERVICE_KEY` is rotated or removed if the Service integration is
  discontinued.
- `OVERRIDE_AUTH_DISABLED` is unset (or explicitly `False`) in production. The application
  enforces this, but the environment should not rely on that guard alone.
- `BACKEND_CORS_ORIGINS` is empty (server-to-server only) or lists specific frontend
  origins, every entry using `https://`, with `*` absent. The config validator enforces
  this in production.
- `CMS_WEBHOOK_SECRET` is set and matches the value in the CMS container.
  The service refuses to start without it in production. Treat as a shared HMAC secret.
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

**No key expiration or rotation mechanism.** M2M API keys and the service key are
static. Key rotation requires updating the environment variable and restarting the service.

**`X-User-Id` existence is not verified against CMS.** The header value is validated
as a non-empty numeric string (matching CMS's integer user ID format) and URL-encoded
before use in CMS API calls. However, a compromised `TRUSTED_SERVICE_KEY` could still
forge any valid numeric user ID — existence in CMS is not confirmed before the local
`User` record is created.

**In-memory rate limit counters reset on restart.** With `MemoryStorage`, a process restart
clears all counters. This is a minor window for abuse immediately after a restart. Redis
storage eliminates this gap.
