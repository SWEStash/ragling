# Authentication

Ragling keeps no accounts or passwords. It checks who is calling, in one of these ways:

| Who calls | Sends | Configure |
|---|---|---|
| People, through your identity provider | `Authorization: Bearer` with its token | [`AUTH_PROVIDER=oidc`](#your-identity-provider) |
| People, through your own backend | `Authorization: Bearer` with a token it signs | [`AUTH_PROVIDER=shared_secret`](#tokens-signed-by-your-backend), the default |
| A trusted backend, such as a chat bot | `X-Service-Key` and `X-User-Id` | [`TRUSTED_SERVICE_KEY`](#a-trusted-backend) |
| Scripts that manage documents | `X-API-Key`, or a token with a permission | [`M2M_API_KEYS` or `AUTH_CONTENT_SCOPE`](#managing-content) |

People can use the chat, conversation, memory and feedback endpoints. The document and
indexing endpoints are only for whoever manages the content.

**Which one do I need?**

- Your website already has users: let its server sign a token for each one.
- Your organization has a login service, such as Keycloak, Auth0 or Google: use its tokens.
- You are connecting a chat bot that already knows who is writing: use the service key.
- You have none of these: run a login service next to Ragling.
  [`examples/keycloak`](../examples/keycloak/README.md) is a working setup to try.

`AUTH_PROVIDER` takes one value, so all tokens come from one place. To accept several
providers, put one in front that connects to the others, such as Keycloak. The service key
and the API keys work together with any of them.

## Your identity provider

Works with Keycloak, Auth0, Google, Authentik, Zitadel, Okta and any other that follows the OpenID
Connect standard. Your website logs people in and sends their token. Ragling checks it with the
provider's public keys, so nothing secret is stored here.

```bash
AUTH_PROVIDER=oidc
AUTH_OIDC_ISSUER=https://id.example.org/realms/main
AUTH_OIDC_AUDIENCE=ragling
```

| Setting | What to put |
|---|---|
| `AUTH_OIDC_ISSUER` | The `iss` of the tokens, character by character: a final `/` counts. Must be `https` in production |
| `AUTH_OIDC_AUDIENCE` | The `aud` of the tokens meant for Ragling. Several can be separated by commas. Usually you register Ragling as an API or resource in the provider. With those that only give ID tokens for this, such as Google, it is the client id of your website |
| `AUTH_OIDC_USER_CLAIM` | What identifies the person. `sub` by default. If you change it, pick something that never changes and is never given to someone else: **not the email** |
| `AUTH_OIDC_JWKS_URL` | Where the public keys are. Only needed when `<issuer>/.well-known/openid-configuration` cannot be reached from the server, as in some Docker networks |

- The token has to be a JWT, signed with RS, PS or ES (256, 384, 512) or EdDSA.
- `exp`, `iss`, `aud` and the user claim are required. Clocks may differ by 30 seconds.
- A token works until it expires, even if the person logs out. Keep them short, about
  5 to 15 minutes.
- If browsers call the API directly, add your website to `BACKEND_CORS_ORIGINS`.

It has been run for real with Keycloak, and tested with invented tokens for the rest. If you use
another provider, please tell us how it goes.

## Tokens signed by your backend

For a website that already has its own users. Its server signs a short token for each of them:

```bash
AUTH_PROVIDER=shared_secret
ASSISTANT_JWT_SECRET=...     # openssl rand -hex 32
```

- The algorithm is HS256. The secret is known only to your server and to Ragling, and must never
  reach the browser: whoever has it can pass for any user.
- `sub`, your id for the user, and `exp` are required.

For example, in Python with [PyJWT](https://pyjwt.readthedocs.io/):

```python
import time
import jwt

token = jwt.encode(
    {"sub": "user-42", "name": "Ada", "exp": int(time.time()) + 600},
    ASSISTANT_JWT_SECRET,
    algorithm="HS256",
)
```

With this method and the previous one, the optional `name` is remembered so that the assistant can
use it.

## A trusted backend

For a backend that identifies users itself, such as a chat bot. Set `TRUSTED_SERVICE_KEY`, and
send with each request:

- `X-Service-Key`: that key.
- `X-User-Id`: who is asking, any text up to 255 characters.

Whoever holds this key can act as any user. Leave it unset if you do not need it.

## Managing content

Either of these gives full access to all documents:

- **API keys.** `X-API-Key` with one of the keys in `M2M_API_KEYS`, which are separated by commas.
  The simplest option. Use a different key for each script, so that you can revoke one alone.
- **Tokens with a permission.** Set `AUTH_CONTENT_SCOPE`, for example to `documents:manage`,
  and give that scope in your identity provider only to the clients or people who manage content.
  Scripts get their token with the *client credentials* flow. **Do not let clients request the
  scope freely:** in some providers, any user of a client could then obtain it.

## Keep user ids stable

The first time somebody calls, Ragling stores their id, and their conversations hang from it.

- Use the same ids in every method. If the bot sends an email in `X-User-Id` and the website a
  number in `sub`, the same person becomes two users.
- **Changing `AUTH_PROVIDER` on a service already in use changes the ids.** People lose sight of
  their conversations unless you update `users.external_id` in the database. And if the new
  provider hands out an id that somebody else had, such as `42`, they would get that person's
  conversations.

## When it does not work

A refused token gets a `401` without details. The reason is in the log:

```bash
docker compose logs api | grep refused
```

A `403` on the document endpoints means that the token is valid but lacks the scope. A `503` means
that the provider cannot be reached, or that `AUTH_OIDC_ISSUER` is not written as the provider does.

If none of these methods suits you, [write your own](developers/extending.md#a-login-method).
