# RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot API for document-grounded question answering. It combines semantic vector search (pgvector), an agent graph (LangGraph), and a configurable LLM provider to answer questions about a document collection. Content is consumed from a CMS.

## Tech stack

| Component | Technology |
|---|---|
| Web framework | FastAPI |
| Agent graph | LangGraph |
| LLM / embeddings | Azure OpenAI (configurable) |
| Vector store | PostgreSQL + pgvector (langchain-postgres) |
| Observability | Langfuse |
| Content source | CMS |
| Database ORM | SQLAlchemy 2 (async) |
| Migrations | Alembic |

---

## Prerequisites

- Python 3.12+
- Docker (for the database in development)
- Tesseract OCR (system), required for image and scanned PDF indexing (see [System dependencies](#system-dependencies))
- Access to the required external services (see [Environment configuration](#environment-configuration))

---

## Setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd rag-api

# 2. Install dependencies (creates .venv automatically)
uv sync --group dev
```

### Environment configuration

```bash
cp .env.example .env
```

Edit `.env` with the real values:

| Variable | Description |
|---|---|
| `ENV` | `development` or `testing` exposes OpenAPI docs; `production` hides them |
| `AI_SERVICE_API_KEY` | Azure OpenAI API key |
| `AI_SERVICE_ENDPOINT` | Azure OpenAI endpoint |
| `AI_SERVICE_CHAT_MODEL_PROVIDER` | LangChain model provider (default: `openai`). See [supported providers](https://python.langchain.com/docs/integrations/chat/) |
| `AI_SERVICE_CHAT_DEPLOYMENT_NAME` | Chat model deployment name, used for RAG generation and tool calling (e.g. `gpt-4o`) |
| `AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME` | _(optional)_ Mid-tier model; falls back to `AI_SERVICE_CHAT_DEPLOYMENT_NAME` |
| `AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME` | _(optional)_ Cheapest tier, used for titles and indexing summaries; fallback: nano → mini → general |
| `AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME` | _(optional)_ Model for Ragas eval metrics and dataset generation; fallback: eval → mini → general |
| `AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME` | Embedding model deployment name |
| `LANGFUSE_PUBLIC_KEY` | Langfuse public key |
| `LANGFUSE_SECRET_KEY` | Langfuse secret key |
| `LANGFUSE_HOST` | Langfuse host (e.g. `https://cloud.langfuse.com`) |
| `CMS_URL` | CMS base URL |
| `CMS_API_TOKEN` | CMS API token |
| `PUBLIC_CONTENT_BASE_URL` | _(optional)_ Public frontend base URL for CMS content pages (e.g. `https://example.org/contents`). When set, the chat API returns `<PUBLIC_CONTENT_BASE_URL>/<source_id>` as the source URL instead of the raw source URL. Requires re-indexing existing content. |
| `POSTGRES_HOST` | PostgreSQL host (e.g. `localhost`) |
| `POSTGRES_PORT` | PostgreSQL port (e.g. `5432`) |
| `POSTGRES_USER` | PostgreSQL user |
| `POSTGRES_PASSWORD` | PostgreSQL password |
| `POSTGRES_DB` | Database name |
| `BACKEND_CORS_ORIGINS` | Comma-separated list of allowed CORS origins for the API, e.g. http://localhost:3000,http://localhost:3001,https://example.com |
| `API_PORT` | API port (default: `8000`) |
| `RAG_THRESHOLD_SCORE` | Cosine similarity threshold for dense retrieval (default: `0.5`) |
| `RAG_BM25_MIN_SCORE` | Minimum BM25 score for sparse results to participate in RRF (default: `0.1`; `0.0` = no filter) |
| `RAG_RETRIEVAL_K` | Candidate documents fetched from each retriever (dense + sparse) before RRF fusion (default: `15`) |
| `RAG_DENSE_OVERFETCH` | Multiplier applied to `RAG_RETRIEVAL_K` by the dense retriever before its availability filter, so hiding content cannot shrink the result set (default: `3`) |
| `RAG_FINAL_K` | Max documents kept per retrieval turn after RRF fusion (default: `12`) |
| `RAG_ACTIVE_CONTEXT_MAX` | _(optional)_ Max docs in the active context pool across conversation turns, LRU by turn, then RRF score (default: `2 × RAG_FINAL_K` = `24`) |
| `CONVERSATION_MESSAGE_WINDOW` | Max recent messages sent to the LLM per turn (default: `20`, `0` = unlimited) |
| `M2M_API_KEYS` | Comma-separated keys for machine-to-machine access (generate with `openssl rand -hex 32`) |
| `ASSISTANT_JWT_SECRET` | Shared secret for verifying HS256 JWTs issued by the frontend gateway (generate with `openssl rand -hex 32`) |
| `TRUSTED_SERVICE_KEY` | Static service key for the Trusted service (generate with `openssl rand -hex 32`) |

---

### CMS API token permissions

The `CMS_API_TOKEN` must be a **Custom** API token with the specific permissions listed below.

#### Creating the token

1. Log in to the CMS admin panel and go to **Settings → API Tokens**.
2. Click **Create new API token**.
3. Fill in the fields:
   - **Name**: e.g. `rag-assistant`
   - **Token duration**: choose an appropriate expiry (or *Unlimited* for non-rotating credentials).
   - **Token type**: select **Custom**.
4. In the **Permissions** section, expand each content type and enable only the permissions listed below.
5. Click **Save**. Copy the token  and paste the value into `CMS_API_TOKEN` in your `.env` file.

#### Required permissions

| Content type | Permissions |
|---|---|
| Autor | `find`, `findOne` |
| Content | `find`, `findOne`, `update` |
| Etiqueta | `find`, `findOne` |
| Publicacion | `find`, `findOne` |
| Users-permissions | `findOne` |

> **Tip:** the *Custom* token type lets you grant the minimum required access. Avoid *Full access* tokens in production.

## Database

### Start PostgreSQL with Docker

```bash
docker run \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=rag_api \
  --name rag_api_db \
  -p 54321:5432 \
  -d pgvector/pgvector:pg18
```

Values must match the `POSTGRES_*` variables in `.env`.

### Run migrations

Alembic migrations create **all** required tables, including the pgvector extension and vector store tables:

```bash
uv run alembic upgrade head
```

Migration chain:

| Revision | Contents |
|---|---|
| `0000` | `vector` extension (pgvector) |
| `0001` | `users`, `conversations` tables |
| `0002` | `embedding_models`, `document_sources`, `document_chunks`, `indexing_queue` tables |
| `0003` | `feedback` table |
| `0004` | conversation archiving |
| `0005` | locale support |
| `0006` | `feedback` scope + `ext_score_id` rename |
| `0007` | `metadata_tsv` + `unaccent` extension (diacritic-insensitive metadata retrieval) |
| `0008` | `language` column nullable |
| `0009` | `document_sources.available` flag + partial index (CMS `available` mirror) |

> **Note:** There is no need to run `CREATE EXTENSION` manually. Migration `0000` creates the `vector` extension and migration `0007` creates the `unaccent` extension (used for diacritic-insensitive metadata-aware retrieval), both with `CREATE EXTENSION IF NOT EXISTS`.

### Additional tables (created at app startup)

On startup, LangGraph automatically creates its checkpointing tables:
`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `store`.

### Rollback migrations

```bash
# Roll back one revision
uv run alembic downgrade -1

# Roll back everything
uv run alembic downgrade base
```

---

## Starting the server

### Development mode (with auto-reload)

```bash
uv run python rag_api/main.py
# or directly with uvicorn:
uv run uvicorn rag_api.main:app --host 0.0.0.0 --port 8000 --reload
```

With `ENV="development"` the interactive API docs are available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Verify the service is running

```bash
curl http://localhost:8000/
# {"service": "OK", "time": 1234567890.0}
```

---

## API endpoints

Application endpoints are prefixed with `/api/v{major}` (e.g. `/api/v1` for version `1.x.x`). The health check at `/` is unprefixed.

#### Chat, feedback, and memory (require user authentication)

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/chat/responses/` | Send a message, get a RAG response |
| `POST` | `/api/v1/chat/responses/stream` | Streaming response (SSE) |
| `GET` | `/api/v1/chat/responses/{response_id}` | Get a response by ID |
| `GET` | `/api/v1/chat/conversations/` | List user conversations (excludes archived) |
| `GET` | `/api/v1/chat/conversations/{conversation_id}` | Get a conversation |
| `PATCH` | `/api/v1/chat/conversations/{conversation_id}` | Update a conversation (e.g. archive) |
| `GET` | `/api/v1/chat/conversations/{conversation_id}/items` | List messages in a conversation |
| `GET` | `/api/v1/chat/memory/` | List all memories for the current user |
| `PUT` | `/api/v1/chat/memory/{key}` | Create or update a user memory |
| `DELETE` | `/api/v1/chat/memory/{key}` | Delete a user memory |
| `POST` | `/api/v1/feedback/` | Submit feedback (e.g. thumbs up/down) on a message |
| `GET` | `/api/v1/feedback/{message_id}` | Get the feedback recorded for a message |

#### Contents and indexing (require `X-API-Key`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/v1/contents/{document_id}` | Get a document by UUID |
| `GET` | `/api/v1/contents/findByCMS` | Find documents by CMS ID |
| `POST` | `/api/v1/indexing/webhook` | CMS webhook (enqueues indexing; also requires `X-CMS-Signature`) |
| `POST` | `/api/v1/indexing/enqueue` | Manually enqueue a document |
| `GET` | `/api/v1/indexing/queue` | List the indexing queue |
| `POST` | `/api/v1/indexing/queue/{job_id}/retry` | Reset a failed job back to pending |

#### Service / public (no authentication)

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Health check, returns `{"service": "OK", "time": <epoch>}` |
| `GET` | `/api/v1/config/` | Public assistant config (currently `assistant_name`) |

---

## Authentication

Three authentication mechanisms coexist:

### User endpoints - frontend gateway (internal HS256 JWT)

Chat endpoints require an HS256 JWT issued by the frontend gateway and signed with the shared secret `ASSISTANT_JWT_SECRET`. The token must include the `sub` (user identifier) and `exp` (expiration) claims.

```
Authorization: Bearer <jwt-hs256>
```

The frontend gateway generates this token in the Auth.js `jwt` callback using `jose`:

```js
// auth.config.js
import { SignJWT, jwtVerify } from 'jose'

const secret = new TextEncoder().encode(process.env.ASSISTANT_JWT_SECRET)

export const authConfig = {
  jwt: {
    async encode({ token }) {
      return new SignJWT(token)
        .setProtectedHeader({ alg: 'HS256' })
        .setSubject(String(token.sub))  // user ID (e.g. CMS user ID)
        .setExpirationTime('1h')
        .sign(secret)
    },
    async decode({ token }) {
      const { payload } = await jwtVerify(token, secret, { algorithms: ['HS256'] })
      return payload
    },
  },
}
```

> `ASSISTANT_JWT_SECRET` must be identical in the frontend gateway and in the RAG assistant.

### User endpoints - Trusted service (service key)

The Trusted service authenticates with a static service key plus the user ID:

```
X-Service-Key: <service-key>
X-User-Id: <service-user-id>
```

The key is configured in `TRUSTED_SERVICE_KEY`. Each user ID becomes the user's `external_id` in the database (created automatically on the first message).

### Machine-to-machine endpoints (API key)

Content and indexing endpoints use static API key authentication:

```
X-API-Key: <api-key>
```

Keys are configured in `M2M_API_KEYS` (comma-separated). The CMS webhook
endpoint (`/api/v1/indexing/webhook`) additionally requires an HMAC-SHA256
signature header `X-CMS-Signature` over the raw body, keyed by
`CMS_WEBHOOK_SECRET` (required in production). See `docs/security.md` §2.5
for details.

To generate a secure key:

```bash
openssl rand -hex 32
```

### Development mode

With `ENV` set to `development` or `testing`, setting `OVERRIDE_AUTH_DISABLED=true` bypasses all authentication checks. (`AUTH_DISABLED` is a read-only computed field derived from it, it is always `False` in production, so authentication can never be disabled there.)

---

## Testing

### Test markers

| Marker | Description | Preconditions |
|---|---|---|
| `unit` | Unit tests with all services mocked | None |
| `integration` | Real DB operations (pgvector, BM25, indexing) | PostgreSQL + pgvector |
| `e2e` | Full pipeline against real services | PostgreSQL + pgvector + LLM credentials + seeded DB |
| `evaluation` | Ragas quality metrics against a seeded eval DB | PostgreSQL + pgvector + LLM credentials + seeded DB + generated dataset |
| `slow` | Performance benchmarks and concurrency tests | PostgreSQL + pgvector |

### General commands

```bash
# All tests
uv run pytest

# Without coverage report (faster)
uv run pytest --no-cov -q

# A specific file
uv run pytest tests/unit/test_generation.py

# A specific test
uv run pytest tests/unit/test_generation.py::TestChatSessionResponseParsing::test_ask_returns_ai_message_and_sources

# Skip slow tests (performance benchmarks, concurrency)
uv run pytest -m "not slow"
```

The HTML coverage report is generated at `htmlcov/index.html`.

### Unit tests

No external services required. All DB, LLM, and HTTP calls are mocked.

```bash
uv run pytest -m unit
```

### Integration tests

Integration tests run against a real PostgreSQL database with pgvector. The LLM and external HTTP calls are mocked, only the database layer is real.

**Preconditions:**

1. PostgreSQL with pgvector running and accessible at the `POSTGRES_*` env vars in `.env`
2. The pgvector extension enabled (`CREATE EXTENSION IF NOT EXISTS vector`, handled automatically by test fixtures)

```bash
uv run pytest -m integration -v
```

Tests that commit data (test_indexing_db, test_hybrid_search_db, test_vectordb) perform surgical cleanup in teardown. To verify no orphan rows remain after a run:

```bash
psql -h localhost -U postgres -d $POSTGRES_DB -c "SELECT COUNT(*) FROM document_sources;"
psql -h localhost -U postgres -d $POSTGRES_DB -c "SELECT COUNT(*) FROM document_chunks;"
```

Row counts should match their pre-test values.

### End-to-end tests

E2E tests exercise the full RAG pipeline with real LLM calls, real embeddings, and real database operations. Documents are seeded into a dedicated `rag_e2e` collection that does not interfere with production data.

**Preconditions:**

1. PostgreSQL with pgvector running
2. Real LLM credentials configured in `.env` (`AI_SERVICE_API_KEY`, `AI_SERVICE_ENDPOINT`, etc.)
3. Sample binary files generated (PDF, DOCX, images used as indexing sources)
4. E2E database seeded via the real indexing pipeline

**Workflow:**

```bash
# 1. Generate sample binary files (one-time, reuse from eval if already done)
make generate-samples

# 2. Seed the e2e database (one-time, or when content/model changes)
make seed-e2e-db

# 3. Run e2e tests
uv run pytest -m e2e -v
```

**Cleanup / re-seeding:**

```bash
# Wipe the rag_e2e collection and re-seed from scratch
make seed-e2e-db-clean
```

If the embedding model configured in `.env` differs from the one used to seed the database, all e2e tests are skipped with a message indicating a re-seed is needed.

### RAG quality evaluation

The evaluation suite measures retrieval quality (faithfulness, relevancy, recall) using [Ragas](https://docs.ragas.io/) against a dedicated `rag_eval` collection. It is stateless, tests only read from the seeded collection.

**Preconditions:**

1. PostgreSQL with pgvector running
2. Real LLM credentials configured in `.env`
3. Sample binary files generated
4. Evaluation database seeded via the real indexing pipeline
5. Synthetic Q&A dataset generated (silver dataset)

**Workflow:**

```bash
# 1. Generate sample binary files (one-time)
make generate-samples

# 2. Seed the evaluation database (one-time, or when content changes)
make seed-eval-db

# 3. Generate single-turn synthetic Q&A pairs with Ragas (one-time, ~$2 in LLM costs)
make generate-eval-data

# 4. Generate multi-turn synthetic conversations (one-time, ~$0.50 in LLM costs)
make generate-multiturn-data

# 5. Run quality gate tests, runs single-turn AND multi-turn suites together
make run-eval
```

Or run steps 1–4 in one shot via the convenience target:

```bash
make eval-prepare && make run-eval
```

**Cleanup / re-seeding:**

```bash
# Wipe the rag_eval collection and re-seed from scratch
make seed-eval-db-clean
```

**Optional - upload to Langfuse:**

```bash
# Upload the silver dataset to Langfuse as a golden dataset for manual review
make upload-eval-langfuse
```

See [docs/evaluation.md](docs/evaluation.md) for the full evaluation strategy, architecture decisions, and production feedback loop.

---

## Production deployment

### System dependencies

The indexing service uses Tesseract OCR to extract text from images (`.jpg`, `.png`, `.tiff`, etc.) and scanned PDFs. Tesseract is an OS-level dependency, not a Python one.

#### In Docker (recommended)

Add to the `Dockerfile` before installing Python dependencies:

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-spa \
    && rm -rf /var/lib/apt/lists/*
```

`tesseract-ocr-spa` installs the Spanish language model. Add other language packs as needed for the content being indexed (e.g. `tesseract-ocr-eng` for English).

#### Local development (Linux/macOS)

```bash
# Debian/Ubuntu
sudo apt-get install tesseract-ocr tesseract-ocr-spa

# macOS (Homebrew)
brew install tesseract
```

#### Local development (Windows)

Download the installer from [UB Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add the installation directory to `PATH`.

> **Note:** Without Tesseract installed, indexing of image files will fail at runtime. Text documents (native-text PDFs, DOCX, HTML) continue to work without it.

---

### Recommended environment variables

```bash
ENV="production"          # Hides OpenAPI docs
BACKEND_CORS_ORIGINS="http://localhost:3000"  # Adjust for your frontend origins
RAG_THRESHOLD_SCORE=0.5          # Cosine similarity threshold for dense retrieval
RAG_BM25_MIN_SCORE=0.1           # Minimum BM25 score for sparse results to enter RRF (0.1 default; 0.0 = no filter)
RAG_RETRIEVAL_K=15               # Candidates fetched from each retriever before RRF fusion
RAG_FINAL_K=12                   # Max documents kept per retrieval turn after RRF fusion
# RAG_ACTIVE_CONTEXT_MAX=24      # Max docs in active context pool across turns (default: 2 * RAG_FINAL_K)
CONVERSATION_MESSAGE_WINDOW=20   # Max recent messages sent to LLM (0 = unlimited)
```

### Start without auto-reload

```bash
uvicorn rag_api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

> With multiple workers, LangGraph's `MemorySaver` does not share state across processes. In production the checkpointer uses PostgreSQL (`AsyncPostgresSaver`), which is shared.

### Recommended deployment order

1. Start the PostgreSQL database using the `pgvector/pgvector` image
2. Run `alembic upgrade head`
3. Start the application (LangGraph tables are created automatically)
4. Verify with `GET /`

### IVFFlat index

The IVFFlat index created in migration `0000` uses `lists=100`, suitable for up to ~1 M vectors. After large ingestion runs, rebuild with:

```sql
-- Adjust probes for desired precision/speed trade-off (default: 1)
SET ivfflat.probes = 10;

-- Reindex if the lists value was changed
REINDEX INDEX ix_<collection_name>_ivfflat;
```
