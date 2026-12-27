# Installing and running Ragling

From an empty server to a service you can maintain. For what happens inside, see the
[architecture](rag_architecture.md).

1. [Requirements](#1-requirements)
2. [Install](#2-install)
3. [Configure](#3-configure)
4. [Load documents](#4-load-documents)
5. [Ask questions](#5-ask-questions)
6. [Go to production](#6-go-to-production)
7. [Back up and restore](#7-back-up-and-restore)
8. [Upgrade](#8-upgrade)
9. [Everyday tasks](#9-everyday-tasks)
10. [Troubleshooting](#10-troubleshooting)

## 1. Requirements

- Docker with Compose, or Python 3.12+, PostgreSQL with pgvector and Tesseract without it.
- About 6 GB of disk for the image and its build, plus your documents.
- An API key from an [AI provider](providers.md), or a machine able to run
  [local models](providers.md#local-models-with-ollama).

## 2. Install

```bash
git clone https://github.com/SWEStash/ragling.git && cd ragling
cp .env.example .env        # then edit it, see the next section
docker compose up --build -d
docker compose logs -f api  # wait for "Application startup complete"
```

The first build downloads the document parsing models and takes several minutes. Database
tables are created and updated every time the service starts.

Check that it answers:

```bash
curl http://localhost:8000/
```

The API is only reachable from the same machine until you put a
[proxy](#6-go-to-production) in front.

**Without Docker**, install the requirements, create a database and run:

```bash
uv sync --no-dev                  # add --extra <provider> if you need one
uv run alembic upgrade head
uv run uvicorn rag_api.main:app --port 8000
```

## 3. Configure

All settings are environment variables, read from `.env`. [`.env.example`](../.env.example)
lists them with their defaults. Restart after a change: `docker compose up -d`.

These are the ones to decide first:

| Setting | What to put |
|---|---|
| `AI_SERVICE_CHAT_MODEL_PROVIDER`, `AI_SERVICE_API_KEY` | Your [provider](providers.md) and its key |
| `AI_SERVICE_CHAT_DEPLOYMENT_NAME` | The model that writes the answers |
| `AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME` | A cheaper one for routing, titles and summaries. Optional, but it saves money |
| `AI_SERVICE_CHAT_OPTIONS`, `AI_SERVICE_CHAT_NANO_OPTIONS` | `{"reasoning_effort": "low"}` with GPT-5 models. [It cuts the cost by a third](decisions.md#6-low-reasoning-is-worth-setting) |
| `AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME`, `AI_SERVICE_EMBEDDING_DIMENSIONS` | The embedding model and its vector size. Choose well: changing it later means indexing everything again |
| `M2M_API_KEYS` | The key your scripts use to manage documents: `openssl rand -hex 32` |
| `AUTH_PROVIDER` and what it needs | How your users identify themselves: with your [identity provider](security.md#21-your-identity-provider-openid-connect), or through [your own backend](security.md#22-tokens-signed-by-your-backend) |
| `OCR_LANGUAGES` | Languages of your scanned documents, such as `eng+fra`. Rebuild after changing it |
| `DEFAULT_LANGUAGE` | Used when the language of a text cannot be detected |
| `RATE_LIMIT_LLM_PER_MINUTE`, `RATE_LIMIT_LLM_PER_DAY` | How much each user can ask, and so how much they can cost you |

## 4. Load documents

```bash
curl -H "X-API-Key: $KEY" http://localhost:8000/api/v1/documents \
  -F files=@handbook.pdf -F external_id=handbook \
  -F title="Volunteer handbook" -F tags=volunteers \
  -F public_url=https://example.org/handbook
```

- **Use `external_id`.** Sending the same one again replaces the document. Without it you
  would get a second copy.
- **Fill in title, authors, tags and date.** They are searched, and shown to the model.
- **Set `public_url`** so answers can link to a page your readers can open.

Indexing happens in the background. To load a folder and see how it goes:

```bash
for f in documents/*.pdf; do
  curl -sH "X-API-Key: $KEY" http://localhost:8000/api/v1/documents \
    -F files=@"$f" -F external_id="$(basename "$f")" > /dev/null
done

curl -H "X-API-Key: $KEY" http://localhost:8000/api/v1/documents
curl -H "X-API-Key: $KEY" "http://localhost:8000/api/v1/indexing/queue?status_filter=failed"
```

API keys are limited to 100 requests per minute (`RATE_LIMIT_M2M_PER_MINUTE`), so pause
between files if you have more. All the fields and formats are in
[indexing](indexing.md#1-submitting-content).

## 5. Ask questions

```bash
curl http://localhost:8000/api/v1/chat/responses/ \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"input": "How do I request a day off?"}'
```

The answer cites its sources in the text, and `sources` says what each number is:

```json
{
  "output_text": "Ask your coordinator two weeks ahead [1].",
  "sources": [
    {"number": 1, "title": "Volunteer handbook", "url": null, "document_id": "handbook"}
  ],
  "conversation_id": "..."
}
```

Only cited sources are listed. An answer that cites nothing has none, for example when the
documents do not cover the question. `url` is where readers can open the document, and it is
null if you gave none; see [indexing](indexing.md#1-submitting-content). Numbers start again
at 1 in every answer. A document hidden later leaves the list, and its number stays in the text.

Send `conversation_id` back to continue the conversation:

```json
{"input": "And who approves it?", "conversation_id": "..."}
```

`/api/v1/chat/responses/stream` takes the same body and sends the answer as it is written,
as server-sent events. With `ENV=development`, every endpoint can be tried at
http://localhost:8000/docs.

Before opening it to people, try questions you know the answer to, and some that your
documents do not answer. [Evaluation](evaluation.md#evaluating-on-your-own-documents) shows
how to measure this.

## 6. Go to production

1. Set `ENV=production`. The service then refuses to start with weak secrets, ignores
   `OVERRIDE_AUTH_DISABLED` and hides `/docs`.
2. Put a proxy with TLS in front, such as Caddy or nginx. Set a request body limit there that
   fits your largest upload, and turn off response buffering for `/chat/responses/stream`.
3. Go through the [security checklist](security.md#7-pre-production-checklist).
4. Watch `GET /` from your monitoring. The container also has its own health check.
5. Schedule [backups](#7-back-up-and-restore), and restore one to see that it works.
6. Set a spending limit at your AI provider.

One process handles both the API and indexing. To run several, point them at the same
database and uploads folder, and set `RATE_LIMIT_STORAGE_URI` to a Redis server so that they
share the limits.

## 7. Back up and restore

Two things hold your data, and they belong together: the database and the uploaded files.
Keep `.env` somewhere safe as well.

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

## 8. Upgrade

```bash
# back up first
git pull
docker compose up --build -d
```

Read the release notes before: some versions ask for a re-index. Going back to an older
version can require restoring the backup, because the database may have changed.

## 9. Everyday tasks

| Task | How |
|---|---|
| Hide a document for a while | `PATCH /documents/{id}` with `{"available": false}`. Free to undo |
| Remove a document | `DELETE /documents/{id}` |
| Retry a failed job | `POST /indexing/queue/{job_id}/retry` |
| Index everything again, after changing the embedding model or the chunk size | `docker compose exec api python -m scripts.reindex_all`, or `make reindex-all`. [Read this first](indexing.md#7-changing-the-embedding-model) |
| Free space left by failed jobs | `docker compose exec api python -m scripts.cleanup_orphan_chunks`. It only reports; add `--apply` to delete |
| Replace an API key | Add the new one to `M2M_API_KEYS`, restart, move your clients, remove the old one |
| See prompts, costs and ratings | Set the `LANGFUSE_*` variables |

## 10. Troubleshooting

| Symptom | Likely cause |
|---|---|
| The service stops at start with "Insecure production config" | A secret is missing or too short. The message names it |
| "... is not installed. Run: uv sync --extra ..." | The image lacks your provider. Build it with `EXTRAS="..." docker compose build` |
| A document stays `pending` | The queue is processing another one, or the last attempt failed and it is waiting to retry. See the queue and `docker compose logs api` |
| A document has `failed_inputs` | That file or page could not be read. Pages that need JavaScript cannot: download and upload them |
| It says the documents do not cover something they do | Look at `GET /documents/{id}/chunks`. If the text is wrong, it was not read well, often a scan in a language missing from `OCR_LANGUAGES`. If it is right, lower `RAG_THRESHOLD_SCORE` or raise `RAG_FINAL_K` |
| `401` on chat endpoints | The token or key is missing or not valid. `docker compose logs api \| grep refused` says why, often a different issuer or audience. See [authentication](security.md#2-authentication) |
| `503` "Tokens cannot be verified" | The identity provider cannot be reached, or `AUTH_OIDC_ISSUER` is not written as the provider does. The log says which |
| `429` | A [rate limit](security.md#4-rate-limiting), yours or the provider's |
| Answers from local models ignore the documents or the rules | A small model, or a context window set too low. See [local models](providers.md#local-models-with-ollama) |
