# Installing and running

From an empty server to a service you can maintain. If you only want to try it, do the
[tutorial](getting-started.md) instead.

## Requirements

- Docker with Compose. Without Docker: Python 3.12 or later, [uv](https://docs.astral.sh/uv/),
  PostgreSQL with [pgvector](https://github.com/pgvector/pgvector), and Tesseract to read scans.
- About 6 GB of free disk, plus your documents. Building the image yourself needs about 10 GB, and
  `docker builder prune` frees part of it, deleting the build cache of your other projects too.
  [Local models](providers.md#local-models-with-ollama) need about 11 GB more.
- An API key from an [AI provider](providers.md), or a machine able to run
  [local models](providers.md#local-models-with-ollama).

## Install

```bash
git clone https://github.com/SWEStash/ragling.git && cd ragling
cp .env.example .env        # then edit it: see below
docker compose up -d
curl http://localhost:8000/
```

The first start downloads the image, 1.4 GB, for Intel, AMD or ARM. Database tables are created and updated every time the
service starts. The API can only be reached from the same machine until you put a
[proxy](#go-to-production) in front.

In `.env`, decide at least:

- The [provider, its key and the models](providers.md#settings-for-each-provider).
- The [embedding model](configuration.md#embeddings). Choose well: changing it later means indexing
  everything again.
- `POSTGRES_PASSWORD`, before the first start.
- `M2M_API_KEYS`, for the scripts that manage documents: `openssl rand -hex 32`.
- How your [users identify themselves](authentication.md).
- `OCR_LANGUAGES`, if you have images of text in other languages than English.

**Without Docker**, create a database, set `POSTGRES_HOST` and the rest in `.env`, and run:

```bash
uv sync --no-dev                  # add --extra <provider> if you need one
uv run --no-dev alembic upgrade head
uv run --no-dev uvicorn rag_api.main:app --port 8000
```

Then [load your documents](documents.md) and try it with questions you know the answer to, and with
some that your documents do not answer.

## Go to production

1. Set `ENV=production`. The service then refuses to start with weak secrets, ignores
   `OVERRIDE_AUTH_DISABLED` and hides `/docs`. `docker compose logs api` says which secret is weak.
   Each needs at least 16 characters, also `POSTGRES_PASSWORD`. If you already started the service
   with the password of the example, change it in the database and then in `.env`:

    ```bash
    docker compose exec db psql -U postgres -c "ALTER USER postgres PASSWORD 'the-new-one'"
    ```

2. Put a proxy with TLS in front, such as Caddy or nginx. Set a request body limit there that
   fits your largest upload, and turn off response buffering for `/chat/responses/stream`.
3. Go through the [security checklist](#security-checklist).
4. Watch `GET /` from your monitoring. It says that the service is running, but does not check the
   database or the AI provider. The container also has its own health check.
5. Schedule [backups](#back-up-and-restore), and restore one to see that it works.
6. Set a spending limit at your AI provider.

One process handles both the API and indexing. To run several, point them at the same
database and uploads folder, and set `RATE_LIMIT_STORAGE_URI` to a Redis server so that they
share the limits.

### Security checklist

- **Tokens from an identity provider** (`AUTH_PROVIDER=oidc`): a token issued for another app of the
  same provider is refused. Try one. `AUTH_CONTENT_SCOPE`, if set, is only given to those who manage
  documents.
- **Tokens signed by your backend** (`AUTH_PROVIDER=shared_secret`): `ASSISTANT_JWT_SECRET` is
  random and has at least 32 bytes. Whoever gets it can pass for any user.
- **`M2M_API_KEYS`** has a different key for each script or site, so that you can remove one without
  changing the rest.
- **`TRUSTED_SERVICE_KEY`** is empty if no backend uses it.
- **`OVERRIDE_AUTH_DISABLED`** is not set. Production ignores it, but do not depend on that alone.
- **`BACKEND_CORS_ORIGINS`** is empty if only servers call the API. Otherwise it lists the exact
  `https://` addresses of your sites.
- **`RATE_LIMIT_ENABLED`** is `true`, and `RATE_LIMIT_STORAGE_URI` points to Redis if you run more
  than one process. Without it each one counts on its own, which multiplies the limits.

What each protection does, and what it does not cover, is in [security](developers/security.md).

## Back up and restore

Two things hold your data, and they belong together: the database and the uploaded files.
Keep `.env` somewhere safe as well. Move the copies to another machine: they have the documents and
conversations of everybody.

```bash
docker compose exec -T db pg_dump -U postgres -Fc ragling > ragling.dump
docker compose cp api:/app/data ./ragling-data
```

To restore on a new installation:

```bash
docker compose up -d --wait db
docker compose exec -T db pg_restore -U postgres -d ragling --clean --if-exists < ragling.dump
docker compose create api
docker compose cp ./ragling-data/. api:/app/data
docker compose run --rm --no-deps -u root --entrypoint chown api -R app:app /app/data
docker compose up -d
```

## Upgrade

```bash
# back up first
git pull
docker compose up -d
```

Read the [changelog](../CHANGELOG.md) before: some versions ask you to index the documents
again. To stay on a release and not on the latest code, use its tag, as in `git checkout v0.6.0`.
Going back to an older version can require restoring the backup, because the database may have
changed.

## Everyday tasks

| Task | How |
|---|---|
| Add, hide or remove documents, or retry a failed one | See [managing documents](documents.md) |
| Delete the data of a person | See [data and privacy](privacy.md#delete-a-persons-data) |
| Index everything again, after changing the embedding model or the chunk size | `docker compose exec api python -m scripts.reindex_all`, or `make reindex-all`. [Read this first](developers/indexing.md#7-changing-the-embedding-model) |
| Free space left by failed jobs | `docker compose exec api python -m scripts.cleanup_orphan_chunks`. It only reports; add `--apply` to delete |
| Replace an API key | Add the new one to `M2M_API_KEYS`, restart, move your clients, remove the old one |
| See each question with its cost and rating | Set up [Langfuse](configuration.md#langfuse) |
| Change the prompts | [Edit them in Langfuse](#edit-the-prompts-in-langfuse) |

## Edit the prompts in Langfuse

The prompts come with the code. With [Langfuse](configuration.md#langfuse) set up, you can edit
them there without installing a new version. Create three text prompts, starting from a copy of the
ones in `rag_api/services/chat.py`:

| Name in Langfuse, unless you change it | Copy | What it does |
|---|---|---|
| `rag-router` | `_ROUTER_SYSTEM_PROMPT` | Decides what each message needs |
| `rag-base` | `_BASE_SYSTEM_PROMPT` | Role and rules, used for greetings |
| `rag-generate` | `_CONTEXT_SYSTEM_PROMPT` | Answers from the documents. It also contains the base prompt |

- Keep the variables between double braces, such as `{{context}}`.
- Keep the part that asks for `<cite>` tags. Without them, answers have no sources.
- Give each version a label equal to `LANGFUSE_TRACING_ENVIRONMENT`, which is `ENV` unless you set
  it. If no version has that label, the one called `latest` is used, except in production.
- Changes take up to an hour to arrive. Restart the service to use them at once.
- If a prompt is missing or Langfuse cannot be reached, the one in the code is used. If you maintain
  your own copy of the code, change it there too, or answers will differ when that happens.

Before using a new router prompt, [test it](developers/evaluation.md#adversarial-routing).

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| The service stops at start with "Insecure production config" | A secret is missing or too short. The message names it |
| "... is not installed. Run: uv sync --extra ..." | You built the image without your provider. Set [`EXTRAS`](providers.md) in `.env` and run `docker compose up --build -d` |
| `500` on every question, or no document is ever indexed | The AI provider refuses the requests: a wrong key, no credit, or a model name it does not have or has retired. `docker compose logs api \| grep "Error code"` says which |
| A document stays `pending` | The queue is processing another one, or the last attempt failed and it is waiting to retry. See the queue and `docker compose logs api` |
| A document has `failed_inputs` | That file or page could not be read. The usual ones are web pages that need JavaScript or refuse programs, and PDFs or images when Tesseract or a language of `OCR_LANGUAGES` is not installed. See `docker compose logs api` |
| It says the documents do not cover something they do | [Look at the text that was read](documents.md#check-what-was-read). If it is wrong, the usual reason is a scan in a language missing from `OCR_LANGUAGES`. If it is right, raise `RAG_FINAL_K`. With another embedding model, try a lower `RAG_THRESHOLD_SCORE` too |
| Answers have no sources | The prompt in Langfuse does not [ask for citations](#edit-the-prompts-in-langfuse) |
| Port 8000 is in use | Set `API_PORT` in `.env` to another one |
| The database refuses the password after you changed it | It keeps the one from the first start. [Change it there too](#go-to-production) |
| `401` on chat endpoints | The token or key is missing or not valid. `docker compose logs api \| grep refused` says why, often a different issuer or audience. See [authentication](authentication.md) |
| `503` "Tokens cannot be verified" | The identity provider cannot be reached, or `AUTH_OIDC_ISSUER` is not written as the provider does. The log says which |
| `429` | A [rate limit](configuration.md#limits), yours or the provider's |
| Answers from local models ignore the documents or the rules | A small model, or a context window set too low. See [local models](providers.md#local-models-with-ollama) |
