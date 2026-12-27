# Ragling

**Ask questions to your own documents, on a small budget.**

Ragling is a self-hosted RAG service: you give it files, web pages or text, and it answers
questions about them in natural language, citing its sources. It is meant for non-profits,
schools, public offices and small teams that cannot pay for a managed platform.

One API process and one PostgreSQL database. No separate vector database, search engine or
message queue.

## How it keeps costs down

- **It only searches when it needs to.** A small model reads each message first. Greetings
  never reach the main model, and rewording an answer does not search again.
- **Small model for small jobs.** Routing, titles and summaries can use a cheaper model
  than the answers.
- **Two searches, no paid reranker.** Meaning (vectors) and exact words (BM25) are combined
  inside PostgreSQL.
- **Nothing is indexed twice.** Unchanged documents are skipped, and hiding or showing one
  costs nothing.
- **Off-topic writing requests are refused without calling the main model**, so nobody uses
  your budget as a free writing assistant. Each user also has a rate limit.
- **Any provider, or none.** OpenAI, Anthropic, Google, Bedrock, Mistral, or
  [local models through Ollama](docs/providers.md#local-models-with-ollama).

**What it cost us:**

| | Cost per 1,000 | Median time |
|---|---|---|
| New questions | $1.93 | 7 s |
| Follow-up questions | $2.24 | 7 s |
| Greetings | $0.12 | 3 s |
| Documents indexed (about 2,000 tokens each) | $0.57 | |

Measured in December 2026 on the nine sample documents with GPT-5 mini for answers, GPT-5
nano for the small jobs and `text-embedding-3-small`, with reasoning set to low. Dollars come from
the tokens used and OpenAI's list prices, not from a bill. Hosting is extra. [Measure your own](docs/evaluation.md#measuring-cost), and see
[how good the answers were](docs/evaluation.md#results-on-the-samples).

## Quick start

You need Docker and an API key from an AI provider.

```bash
git clone https://github.com/SWEStash/ragling.git && cd ragling
cp .env.example .env
```

In `.env`, set `AI_SERVICE_API_KEY`, and for this local trial also:

```bash
M2M_API_KEYS=a-long-random-string      # openssl rand -hex 32
OVERRIDE_AUTH_DISABLED=true            # no user login; ignored in production
```

Start it. The first build downloads the document parsing models and takes several minutes;
the image is about 4 GB.

```bash
docker compose up --build
```

Add a document and ask about it:

```bash
curl -H "X-API-Key: a-long-random-string" http://localhost:8000/api/v1/documents \
  -F files=@handbook.pdf -F title="Volunteer handbook" -F tags=volunteers

curl http://localhost:8000/api/v1/chat/responses/ \
  -H "Content-Type: application/json" -d '{"input": "How do I request a day off?"}'
```

Indexing runs in the background: `GET /api/v1/documents` shows when the document is
`indexed`. All endpoints are at http://localhost:8000/docs.

**Next: [installing, configuring and running it](docs/operations.md)**, with backups,
upgrades and troubleshooting.

## What it does

- Reads PDF, Word, PowerPoint, Excel, HTML, Markdown, text, scanned images, ZIP and RAR
  files, web pages and YouTube transcripts.
- Uses titles, authors, tags and dates when searching, if you provide them.
- Keeps conversations, remembers facts about each user, and streams its answers.
- Works in any language the models know, and answers in the user's, whichever language the
  documents are in. English is the default.
- Optionally records traces, prompts and user feedback in Langfuse.
- Includes an evaluation suite you can [run on your own documents](docs/evaluation.md).

It has no user interface: it is an API for your website, app or chat bot.

## API

| | |
|---|---|
| `POST /api/v1/documents` | Add or replace a document |
| `GET, PATCH, DELETE /api/v1/documents/{id}` | Inspect, describe, hide or remove it |
| `GET /api/v1/indexing/queue` | Follow the indexing jobs |
| `POST /api/v1/chat/responses/` | Ask; add `stream` to the path for streaming |
| `/api/v1/chat/conversations/`, `/api/v1/chat/memory/` | A user's conversations and memories |
| `POST /api/v1/feedback/` | Rate an answer |

Chat endpoints take a token from your identity provider (any with OpenID Connect, such as
Keycloak, Auth0 or Google) or from your own backend. Content endpoints take an API key, or a
token with permission. See [authentication](docs/security.md#2-authentication).

## Before using it with real people

- Follow the [production steps](docs/operations.md#6-go-to-production).
- Read what your AI provider does with the text it receives. Documents and questions are
  sent to it, unless you run local models.
- Answers can be wrong. Show the cited sources next to them.

## Development

Python 3.12+, [uv](https://docs.astral.sh/uv/), PostgreSQL with pgvector, and Tesseract for
scanned documents.

```bash
make setup
uv run alembic upgrade head
make dev          # http://localhost:8000/docs
make test-unit    # needs nothing running
make help         # everything else
```

[Installing and running](docs/operations.md) ·
[Architecture](docs/rag_architecture.md) ·
[Decisions](docs/decisions.md) ·
[Indexing](docs/indexing.md) ·
[Providers](docs/providers.md) ·
[Security](docs/security.md) ·
[Testing](docs/testing.md) ·
[Evaluation](docs/evaluation.md) ·
[Contributing](CONTRIBUTING.md)

## License

[MIT](LICENSE), including the sample documents and evaluation questions, which were written
for this project. Dependencies keep their own licenses.
