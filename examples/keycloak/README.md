# Ragling with Keycloak

A complete login setup to try on your computer. The passwords are public: do not use it
in production.

From the root of the repository, with your AI provider already in `.env`:

```bash
docker compose -f compose.yaml -f examples/keycloak/compose.yaml up --build -d
```

Keycloak takes a minute or two to start. Wait until this prints `ready`:

```bash
until curl -sf http://localhost:8080/realms/ragling > /dev/null; do sleep 2; done; echo ready
```

It creates a realm called `ragling` with a user, `ada`, and two clients:

| Client | Stands for | Can |
|---|---|---|
| `web` | Your website, where people log in | Ask, as that person |
| `loader` | A script of yours | Manage documents, because it has the scope `documents:manage` |

Upload a document as the script:

```bash
KC=http://localhost:8080/realms/ragling/protocol/openid-connect/token

TOKEN=$(curl -s $KC -d grant_type=client_credentials -d client_id=loader \
  -d client_secret=loader-example-secret | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')

curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/api/v1/documents \
  -F text="The library opens at nine." -F title="Opening hours"
```

Ask as Ada. A real website sends her to Keycloak's login page instead of asking for her
password:

```bash
TOKEN=$(curl -s $KC -d grant_type=password -d client_id=web -d username=ada -d password=ada \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')

curl http://localhost:8000/api/v1/chat/responses/ -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -d '{"input": "When does the library open?"}'
```

Ada's token gets a `403` on the document endpoints. Keycloak's console is at
http://localhost:8080 (`admin` / `admin`).

To stop it, use the same two files. Without the second one, Keycloak would stay running:

```bash
docker compose -f compose.yaml -f examples/keycloak/compose.yaml down
```

To use your own provider, see [authentication](../../docs/authentication.md).
