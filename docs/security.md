# Developer Guide: Security

## 1. Overview

Ragling is a backend. It leaves logging people in to your identity provider or to your own
backend, and it expects a TLS proxy in front of it. Three kinds of caller exist: people, a
trusted backend acting for them, and whoever manages the content. Each has its own
credential.

---

## 2. Authentication

Ragling does not keep accounts or passwords. It checks who is calling, in one of these ways:

| Who calls | Sends | Configure |
|---|---|---|
| People, through your identity provider | `Authorization: Bearer` with its token | [`AUTH_PROVIDER=oidc`](#21-your-identity-provider-openid-connect) |
| People, through your own backend | `Authorization: Bearer` with a token it signs | [`AUTH_PROVIDER=shared_secret`](#22-tokens-signed-by-your-backend), the default |
| A trusted backend, such as a chat bot | `X-Service-Key` and `X-User-Id` | [`TRUSTED_SERVICE_KEY`](#23-trusted-service-key) |
| Scripts that manage documents | `X-API-Key`, or a token with a permission | [`M2M_API_KEYS`, `AUTH_CONTENT_SCOPE`](#24-managing-content) |

People can use the chat, conversation, memory and feedback endpoints. The document and
indexing endpoints are only for whoever manages content.

If you have no identity provider and no backend with users, run one next to Ragling.
[`examples/keycloak`](../examples/keycloak/README.md) is a working setup to start from.

`AUTH_PROVIDER` takes one value, so all tokens come from one place. To accept several
providers, put one in front that connects to the others, such as Keycloak. The service key
and the API keys work together with any of them. The code is in `rag_api/auth/`.

### 2.1 Your identity provider (OpenID Connect)

Works with Keycloak, Auth0, Google, Authentik, Zitadel, Okta and any other that follows the
standard. Your website logs people in and sends their token; Ragling checks it with the
provider's public keys. Nothing secret is stored here.

```bash
AUTH_PROVIDER=oidc
AUTH_OIDC_ISSUER=https://id.example.org/realms/main
AUTH_OIDC_AUDIENCE=ragling
```

| Setting | What to put |
|---|---|
| `AUTH_OIDC_ISSUER` | The `iss` of the tokens, character by character: a final `/` counts. Must be `https` in production |
| `AUTH_OIDC_AUDIENCE` | The `aud` of the tokens meant for Ragling. Several can be separated by commas. Usually you register Ragling as an API or resource in the provider; with those that only give ID tokens for this, such as Google, it is the client id of your website |
| `AUTH_OIDC_USER_CLAIM` | What identifies the person. `sub` by default. If you change it, pick something that never changes and is never given to someone else: **not the email** |
| `AUTH_OIDC_JWKS_URL` | Where the public keys are. Only needed when `<issuer>/.well-known/openid-configuration` cannot be reached from the server, as in some Docker networks |

- The token has to be a JWT. For opaque tokens, write [your own method](#26-another-method).
- Accepted algorithms: RS, PS and ES (256, 384, 512) and EdDSA. Never HS256.
- `exp`, `iss`, `aud` and the user claim are required. Clocks may differ by 30 seconds.
- Keys are fetched when the first token arrives, and again every hour or when an unknown key
  appears, at most once every 30 seconds. If the provider is down, the known keys stay in
  use. With none yet, the answer is `503`.
- A token is valid until it expires, even if the person logs out. Keep them short, about
  5 to 15 minutes.
- If browsers call the API directly, add your website to `BACKEND_CORS_ORIGINS`.

### 2.2 Tokens signed by your backend

For a website that already has its own users: its server signs a short token for each of
them, for example from a NextAuth session.

- **Algorithm**: HS256, with `ASSISTANT_JWT_SECRET`, a secret that only your server and
  Ragling know. It must never reach the browser
- **Required claims**: `sub` (your user id) and `exp`

With both this method and 2.1, the optional `name` claim is stored once as a memory so the
assistant can use it. It is cut to one line of 100 characters because it becomes part of the
prompt.

Invalid and expired tokens get a `401`. The reason is in the log, not in the response.

### 2.3 Trusted service key

For a backend that identifies users itself, such as a chat bot.

- **Headers**: `X-Service-Key` and `X-User-Id` (any string up to 255 characters)
- **Secret**: `TRUSTED_SERVICE_KEY`, compared in constant time
- Whoever holds this key can act as any user. Leave it unset if you do not need it

### 2.4 Managing content

`require_content_access()` in `rag_api/dependencies.py` accepts either of these. The document
endpoints check it before reading the request body.

- **API keys.** `X-API-Key` with one of the keys in `M2M_API_KEYS`, separated by commas and
  compared in constant time. The simplest option.
- **Tokens with a permission.** Set `AUTH_CONTENT_SCOPE`, for example to `documents:manage`,
  and give that scope in your provider only to the clients or people who manage content. It is
  read from the `scope`, `scp` or `permissions` claim. Scripts get their token with the
  *client credentials* flow. Off unless you set it. **Do not let clients request the scope
  freely:** in some providers, any user of a client could then obtain it.

Both give full access to all documents. A valid token without the scope gets a `403`.

### 2.5 User identity

The first time somebody calls, a `User` row is created with their id. Ownership checks use
the internal `user.id`, and `user.external_id` keeps the id exactly as received.

- Use the same ids in every method. If the bot sends an email in `X-User-Id` and the website
  a `sub`, the same person becomes two users.
- **Changing `AUTH_PROVIDER` on a service already in use changes the ids.** People lose sight of
  their conversations unless you update `users.external_id`. And if the new provider hands out
  an id that somebody else had, such as `42`, they would get that person's conversations.

### 2.6 Another method

For anything else, such as opaque tokens or a session service, publish a package that exposes
an `AuthSpec` under the entry point group `ragling.auth`, and choose it by name in
`AUTH_PROVIDER`:

```toml
[project.entry-points."ragling.auth"]
acme = "ragling_acme:SPEC"
```

```python
from rag_api.auth import AuthSpec, AuthUnavailable, Identity, InvalidToken


def build(settings):  # once, at startup
    async def authenticate(token: str) -> Identity:
        session = await look_up(token)  # raise AuthUnavailable if it cannot be checked
        if session is None:
            raise InvalidToken("unknown session")
        return Identity(user_id=session.user_id, name=session.name)

    return authenticate


SPEC = AuthSpec(name="acme", build=build)
```

It must be fast, or keep a cache: it runs on every request. `scopes` in `Identity` is what
`AUTH_CONTENT_SCOPE` is compared with.

### 2.7 Development Mode Bypass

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
| **M2M / Internal** | All `/indexing/*`, all `/documents/*` | SHA-256(api_key)[:16], or the owner of the token | 100 req/min |

The M2M key stored in the rate limiter is the first 16 hex characters of the SHA-256 hash
of the raw API key. The raw key never reaches the storage layer.

### 4.3 Why Only Two Tiers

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

### 4.5 Configuration

| Variable | Default | Purpose |
|---|---|---|
| `RATE_LIMIT_ENABLED` | `True` | Master switch; set to `False` to disable globally |
| `RATE_LIMIT_STORAGE_URI` | `"memory://"` | Storage backend URI (`memory://` or `redis://host:6379/0`) |
| `RATE_LIMIT_LLM_PER_MINUTE` | `5` | LLM tier burst cap per user per minute |
| `RATE_LIMIT_LLM_PER_DAY` | `50` | LLM tier sustained cap per user per day |
| `RATE_LIMIT_M2M_PER_MINUTE` | `100` | M2M tier cap per API key or token owner per minute |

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

- With `AUTH_PROVIDER=oidc`: tokens issued for another app of the same provider are refused
  (try one), and `AUTH_CONTENT_SCOPE`, if set, is only granted to those who manage content.
- With `AUTH_PROVIDER=shared_secret`: `ASSISTANT_JWT_SECRET` is a strong random secret (≥ 32 bytes). Compromise of this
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
tokens. `AUTH_PROVIDER=oidc` does not have this problem.

**Tokens cannot be revoked one by one.** They work until they expire.

**M2M keys are unscoped.** All API keys in `M2M_API_KEYS` grant identical permissions.
There is no way to restrict a key to a subset of M2M endpoints (e.g., read-only access to
the indexing queue).

**No key expiration or rotation mechanism.** M2M API keys and the trusted service key are
static. Rotation requires updating the environment variable and restarting the service.
Scripts can use expiring tokens instead ([2.4](#24-managing-content)).

**In-memory rate limit counters reset on restart.** With `MemoryStorage`, a process restart
clears all counters. This is a minor window for abuse immediately after a restart. Redis
storage eliminates this gap.
