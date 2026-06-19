# Testing Design & Strategy

This document explains the overall testing strategy, design decisions, fixture architecture, and practical guidance for writing and running tests. For a deep dive into the evaluation tier (Ragas metrics, silver/golden datasets, Langfuse integration), see [evaluation.md](evaluation.md).

---

## Overview & Testing Philosophy

The test suite follows a four-tier pyramid with **progressive realism**: each tier adds external dependencies while the tier below remains fast and fully isolated.

| Tier | Marker | External services | Speed | Purpose |
|---|---|---|---|---|
| **Unit** | `unit` | None (fully mocked) | ~seconds | Logic correctness, config validation, router contracts |
| **Integration** | `integration` | PostgreSQL + pgvector | ~seconds | Real SQL, LangGraph flows with mocked LLM |
| **E2E** | `e2e`, `slow` | DB + LLM + Langfuse | ~minutes | Full HTTP pipeline with real services |
| **Evaluation** | `evaluation` | DB + LLM + Langfuse | ~minutes | Ragas quality gates on silver dataset |

E2E and evaluation tests use **dedicated pgvector collections** (`rag_e2e`, `rag_eval`) that never interfere with each other or production data.

---

## Running Tests (Quick Reference)

```bash
# All tests (unit + integration + e2e + evaluation)
uv run pytest

# By tier
uv run pytest -m unit
uv run pytest -m integration
uv run pytest -m e2e -v
uv run pytest -m evaluation -v

# Skip slow tests
uv run pytest -m "not slow"

# Without coverage (faster)
uv run pytest --no-cov

# Single file or function
uv run pytest tests/unit/test_config.py
uv run pytest tests/unit/test_config.py::test_function_name
```

### One-time setup for E2E / Evaluation

```bash
make generate-samples        # generate binary test files (PDF, DOCX, etc.)
make seed-e2e-db             # seed rag_e2e collection (requires AI credentials)
make seed-eval-db            # seed rag_eval collection
make generate-eval-data      # generate silver Q&A pairs (~$2 in LLM costs)
make generate-multiturn-data # generate multi-turn conversations (~$0.50 in LLM costs)
```

**Re-seeding required after metadata-aware retrieval changes.** Schema migration
`0007` adds the `metadata_tsv` column to `document_sources` and creates the
`unaccent` extension. Both the embedded chunk text (now prefixed with
`[Metadatos: …]`) and the document-level `metadata_tsv` are populated at index
time, so existing test/eval/e2e databases must be re-seeded with the `-clean`
variants after applying the migration:

```bash
uv run alembic upgrade head
make seed-e2e-db-clean
make seed-eval-db-clean
make seed-user-content-eval-db-clean
```

The hand-crafted eval dataset JSON files (`tests/evaluation/datasets/*.json`) do
not need regeneration.

### Makefile targets

| Target | Command | Purpose |
|---|---|---|
| `generate-samples` | `uv run python tests/samples/generate.py` | Generate 27 binary test files |
| `seed-e2e-db` | `uv run python scripts/seed_e2e_database.py` | Seed `rag_e2e` collection |
| `seed-e2e-db-clean` | `uv run python scripts/seed_e2e_database.py --clean` | Wipe and re-seed `rag_e2e` |
| `seed-eval-db` | `uv run python scripts/seed_eval_database.py` | Seed `rag_eval` collection |
| `seed-eval-db-clean` | `uv run python scripts/seed_eval_database.py --clean` | Wipe and re-seed `rag_eval` |
| `generate-eval-data` | `uv run python scripts/generate_eval_dataset.py` | Generate silver eval dataset |
| `generate-multiturn-data` | `uv run python scripts/generate_multiturn_dataset.py` | Generate multi-turn conversation dataset |
| `eval-prepare` | (chained) | Generate samples + seed eval DB + generate both datasets |
| `run-eval` | `uv run pytest -m evaluation -v` | Run full evaluation suite (single-turn + multi-turn) |
| `run-e2e` | `uv run pytest -m e2e -v` | Run E2E suite |

---

## Test Directory Structure

```
tests/
├── conftest.py                        # Root fixtures (factories, mocks, DB, FastAPI client)
├── helpers.py                         # Shared helpers for LangGraph mock responses
├── fixtures/
│   └── sample_documents.py            # 25-document deterministic corpus + embeddings
├── samples/
│   ├── generate.py                    # Binary file generator (PDF, DOCX, PPTX, etc.)
│   ├── _verify.py                     # Verification helper for generated samples
│   ├── content/                       # 9 topic modules with BM25 anchor phrases
│   │   ├── __init__.py                # SHARED_TERMS cross-topic anchor mapping
│   │   ├── embeddings.py
│   │   ├── feature_engineering.py
│   │   ├── mlops_lifecycle.py
│   │   ├── neural_architectures.py
│   │   ├── gradient_descent.py
│   │   ├── model_evaluation.py
│   │   ├── ensemble_methods.py
│   │   ├── transfer_learning.py
│   │   └── bias_variance.py
│   └── generated/                     # Output: 27 files (3 sizes × 9 formats)
├── unit/
│   ├── test_config.py                 # Settings validation, env var parsing
│   ├── test_auth.py                   # Authentication middleware
│   ├── test_retrieval.py              # Dense/sparse retrieval nodes, RRF fusion
│   ├── test_generation.py             # Generate node, prompt management
│   ├── test_graph_nodes.py            # LangGraph node functions
│   ├── test_indexing.py               # Indexing service logic
│   ├── test_feedback_model.py         # Feedback Pydantic models
│   ├── test_feedback_service.py       # Feedback service logic
│   ├── test_conversations_router.py   # Conversations endpoint contracts
│   ├── test_indexing_router.py        # Indexing endpoint contracts (webhook, enqueue, queue, retry)
│   ├── test_contents_router.py        # Contents endpoint contracts (get doc, find by CMS)
│   └── test_responses_router.py       # Responses endpoint contracts
├── integration/
│   ├── conftest.py                    # Shared fixtures (indexing_db_session, cleanup_source/queue, etc.)
│   ├── test_vectordb.py               # PGVectorStore CRUD with real pgvector
│   ├── test_db_models.py              # SQLAlchemy ORM model persistence
│   ├── test_indexing_db.py            # Indexing pipeline → real PostgreSQL
│   ├── test_indexing_pipeline.py      # IndexingService with mocked I/O
│   ├── test_webhook_integration.py    # CMS webhook → enqueue → real PostgreSQL
│   ├── test_indexing_queue.py         # Queue claim, retry, list against real PostgreSQL
│   ├── test_graph_flows.py            # Full LangGraph state machine execution
│   ├── test_hybrid_search_db.py       # BM25 + vector hybrid search
│   ├── test_feedback_integration.py   # Feedback persistence
│   └── test_langfuse.py              # Langfuse tracing integration
├── e2e/
│   ├── conftest.py                    # Real service fixtures, prerequisite guards
│   └── test_rag_pipeline.py           # Full HTTP → RAG → response tests
└── evaluation/
    ├── conftest.py                    # Eval fixtures, silver dataset loading, multi-turn replay helpers
    ├── test_ragas_metrics.py          # Ragas single-turn quality gate tests
    └── test_multiturn_metrics.py      # Multi-turn conversation quality gate tests
```

---

## Fixture Architecture

### Root `tests/conftest.py`

Fixtures are organized into categories:

#### Factory fixtures

| Fixture | Purpose |
|---|---|
| `fake_settings(**overrides)` | Create a `Settings` instance with caller-supplied overrides |
| `make_conversation(...)` | Create mock Conversation objects with customizable fields |

#### Sample data fixtures

| Fixture | Purpose |
|---|---|
| `sample_documents` | 3 LangChain Documents (small corpus for unit tests) |
| `sample_documents_with_scores` | Documents paired with relevance scores |
| `sample_documents_full` | Full 25-document corpus from `tests/fixtures/sample_documents.py` |
| `sample_embeddings` | Pre-computed 1536-dim embeddings aligned with full corpus |
| `sample_human_message` | A `HumanMessage` in Spanish |
| `sample_ai_message` | An `AIMessage` response |
| `sample_system_message` | A `SystemMessage` with assistant name |
| `langgraph_state` | A representative `RAGAssistant.State` snapshot |

#### Mock service fixtures

| Fixture | Purpose |
|---|---|
| `mock_vector_store` | Mock PGVectorStore returning sample documents |
| `mock_db_session_factory` | Mock async session for BM25 search SQL simulation |
| `mock_chat_model` | Mock chat model with `ainvoke` and `bind_tools` |
| `mock_embedding_model` | Mock embedding model (1536-dim constant vectors) |
| `mock_langfuse_handler` | Mock Langfuse callback handler |
| `mock_langfuse_client` | Mock Langfuse client with `get_prompt().compile()` |

#### Assembled test doubles

| Fixture | Purpose |
|---|---|
| `mock_rag_assistant` | Fully mocked RAGAssistant (no real LangGraph) |
| `mock_chat_session` | ChatSession wired to the mocked assistant |
| `async_client` | Full FastAPI test client with all externals patched |

#### Database fixtures (integration tests)

| Fixture | Scope | Purpose |
|---|---|---|
| `pg_connection_string` | session | DATABASE_URI from Settings |
| `pg_sync_engine` | session | Sync SQLAlchemy engine, ensures pgvector extension |
| `pg_async_engine` | session | Async SQLAlchemy engine |
| `pg_session_factory` | session | Sessionmaker bound to test engine |
| `pg_session` | function | Per-test session with **SAVEPOINT rollback** |
| `pg_async_session` | function | Per-test async session with SAVEPOINT rollback |
| `pg_clean_tables` | function | Registers langchain_ids for surgical DELETE in teardown |
| `create_custom_schema` | session | Asserts all ORM tables exist (never creates/drops) |
| `pg_engine_v2` | session | PGEngine wrapper for langchain_postgres v2 API |
| `test_vector_store` | function | Real PGVectorStore with mock embeddings |

### E2E conftest (`tests/e2e/conftest.py`)

All fixtures are **session-scoped** and connect to real services:

- **Prerequisite guard**: `_require_e2e_prerequisites()` skips all tests if credentials are missing, the manifest doesn't exist, the embedding model has changed, or `AUTH_DISABLED` is not `True`
- **Real AI models**: `e2e_embedding_model`, `e2e_chat_model` (Azure OpenAI)
- **Real database**: `e2e_sync_engine`, `e2e_async_engine`, `e2e_vector_store` (reads from `rag_e2e` collection)
- **Real RAGAssistant**: `e2e_assistant` with real LangGraph graph and all service parameters from Settings
- **HTTP client**: `e2e_client` overrides the `get_assistant` dependency to inject the e2e-configured assistant. Also patches `generate_title` to return a static title, avoiding extra LLM calls per conversation
- **Session-scoped cleanup**: `_e2e_cleanup_db` deletes conversation and feedback rows created during the test session (by `created_at >= session_start`)

**Design notes:**
- `get_current_user` and `get_async_db` are **NOT** overridden — e2e uses the real database and the `AUTH_DISABLED` dev-user path
- LangGraph checkpoints use `MemorySaver` (in-memory only, no checkpoint persistence to DB)

### Evaluation conftest (`tests/evaluation/conftest.py`)

Similar to E2E but reads from `rag_eval` collection. Provides fixtures for both evaluation tiers:
- `eval_dataset`: loads single-turn silver Q&A pairs from `tests/fixtures/eval_dataset_silver.json`
- `mt_dataset`: loads multi-turn conversations from `tests/fixtures/eval_multiturn_dataset.json`
- `replay_conversation()`: async helper that replays a multi-turn conversation through the real RAGAssistant with LangGraph checkpointing, collecting per-turn responses and retrieved contexts
- `build_ragas_multiturn_sample()`: converts replayed conversations into Ragas `MultiTurnSample` objects

See [evaluation.md](evaluation.md) for details.

### Shared helpers (`tests/helpers.py`)

Helper functions for configuring LangGraph mock responses:

| Function | Purpose |
|---|---|
| `_make_tool_call_response(query, call_id)` | Create AIMessage with `retrieve` tool call |
| `_make_direct_response(content)` | Create AIMessage with no tool calls |
| `_setup_direct_answer(mock_chat_model, content)` | Configure mocks for direct LLM answer path |
| `_setup_retrieval_path(mock_chat_model, query, final_answer)` | Configure mocks for retrieve → generate path |

---

## Unit Tests — Design & Patterns

### Managing import-time side effects

`rag_api` modules execute side effects at import time: `get_settings()` loads env vars, AI models are instantiated, and the DB engine is created. Unit tests handle this by:

1. **Patching at the source module** before importing — e.g., `patch("rag_api.services.ai.OpenAIEmbeddings")` ensures the mock survives `importlib.reload()`
2. **Reloading modules** after patching — the `async_client` fixture reloads `rag_api.services.ai`, `rag_api.database`, `rag_api.services.chat`, and `rag_api.main` in dependency order
3. **Overriding FastAPI dependencies** — `app.dependency_overrides[get_async_db]` and `app.dependency_overrides[get_current_user]` replace real DB sessions and auth

### The `async_client` fixture

This is the main fixture for unit testing HTTP endpoints. It:

1. Patches all external constructors (`OpenAIEmbeddings`, `init_chat_model`, `create_engine`, `PGEngine`, `AsyncPostgresSaver`, `CallbackHandler`)
2. Reloads application modules so patches take effect
3. Patches `RAGAssistant` constructor to return `mock_rag_assistant`
4. Overrides FastAPI `get_async_db` and `get_current_user` dependencies
5. Creates an `httpx.AsyncClient` with `ASGITransport`

### What to mock and what NOT to mock

**Mock**: LLM API calls, database connections, Langfuse, external HTTP (CMS), file I/O

**Don't mock**: Pydantic validation, pure functions (RRF fusion, config parsing, message sanitization), FastAPI routing/serialization, LangGraph state transitions (test these in integration)

---

## Integration Tests — Design & Patterns

### Real PostgreSQL, mocked LLM

Integration tests connect to a real PostgreSQL instance with pgvector. The DB URL comes from `Settings().DATABASE_URI`. External API calls (LLM, CMS) are mocked.

### CMS HTTP isolation

The CMS webhook is a **trigger only** — the router reads only `event`, `model`/`uid`, and `entry.documentId`/`locale`. All other entry fields are ignored because canonical data is always re-fetched from the CMS API inside `_handle_index()`.

Two functions make real HTTP calls to CMS:

| Function | Method | Purpose |
|---|---|---|
| `fetch_cms_content()` | GET `/api/contents/{id}` | Fetch full entry for indexing |
| `_update_cms_post_index()` | PUT `/api/contents/{id}` | Write back `indexed_at` timestamp + `resumen` |

Both are **always patched** in integration tests that call `_handle_index()`:

```python
with (
    patch("rag_api.services.indexing.fetch_cms_content", AsyncMock(...)),
    patch("rag_api.services.indexing._load_source", AsyncMock(...)),
    patch("rag_api.services.indexing.generate_summary", AsyncMock(...)),
    patch("rag_api.services.indexing.IndexingService._update_cms_post_index", AsyncMock()),
):
```

Tests that only exercise queue management (`enqueue_document`, `claim_next_job`, `retry_job`, `list_queue`) never reach HTTP code paths — no CMS mocking is needed.

The `_update_cms_post_index` write-back would normally trigger a CMS webhook loop. The cooldown mechanism (`INDEXING_POST_INDEX_COOLDOWN_SECONDS`) prevents this in production; in tests it is mocked to `AsyncMock()`.

### SAVEPOINT rollback per test

The `pg_session` and `pg_async_session` fixtures use **SAVEPOINT** (nested transactions) to isolate each test:

```python
session.begin_nested()  # SAVEPOINT
yield session
session.rollback()      # Undo all changes
```

This is faster than TRUNCATE and doesn't affect other tests running in the same session-scoped engine.

### Surgical cleanup with `pg_clean_tables`

For tests that commit data outside the SAVEPOINT (e.g., PGVectorStore operations that manage their own transactions), `pg_clean_tables` tracks inserted `langchain_id` values and DELETEs only those rows in teardown:

```python
def test_something(pg_clean_tables, test_vector_store):
    ids = await seed_vector_store(test_vector_store)
    pg_clean_tables(*ids)  # Register for cleanup
    # ... test logic ...
    # Teardown: only registered rows are deleted
```

### `_IDX_PREFIX` safety net for indexing tests

`test_indexing_db.py` prefixes all test `source_id` values with `"test-idx-"`. A safety-net cleanup sweep in teardown catches orphaned rows even if a test crashes before registering explicit cleanup.

### Integration conftest fixtures (`tests/integration/conftest.py`)

Shared fixtures extracted for indexing integration tests:

| Fixture | Purpose |
|---|---|
| `indexing_db_session` | Per-test async session that COMMITS (required by IndexingService) |
| `indexing_vector_store` | Real PGVectorStore with mock embeddings for `rag_int_test` |
| `cleanup_source` | Tracks (source_type, source_id) pairs; deletes DocumentSource + DocumentChunk + pgvector rows in teardown |
| `cleanup_queue` | Tracks IndexingQueue IDs; deletes queue rows in teardown; safety-net sweep for `_IDX_PREFIX` |
| `embedding_model_row` | Ensures one active EmbeddingModel row exists; removes in teardown if inserted |
| `indexing_service` | IndexingService wired to real DB + real vector store + test settings |

### The `create_custom_schema` guard

This session-scoped fixture asserts that all ORM tables (from `rag_api.models.db.Base`) exist in the database. It **never creates or drops tables** — schema management is handled by Alembic. If tables are missing, the fixture fails with a message to run `alembic upgrade head`.

### Testing LangGraph flows

`test_graph_flows.py` exercises the full compiled LangGraph state machine with mocked LLM responses. The shared helpers in `tests/helpers.py` configure the mock chat model to return either a direct answer or a tool-call-then-generate sequence. This tests real graph traversal, multi-turn conversations, session isolation, and timing constraints without hitting the LLM API.

---

## E2E Tests — Design & Patterns

### Real services, dedicated collection

E2E tests use real Azure OpenAI (embeddings + chat), real PostgreSQL with pgvector, and optionally real Langfuse. All data lives in the `rag_e2e` collection, seeded by `scripts/seed_e2e_database.py`.

### E2E prerequisites

E2E tests require:
- Real AI service credentials (`AI_SERVICE_API_KEY` set and not `"test-key"`)
- Seeded database (`tests/fixtures/e2e_db_manifest.json` must exist)
- Matching embedding model (manifest model must match current config)
- **`AUTH_DISABLED=True`** — set `OVERRIDE_AUTH_DISABLED=true` in `.env` or use `ENV=development`. Without this, all requests return 401

E2E tests write to the same database configured in `.env`. The cleanup fixture removes test-created rows on teardown, but the "dev-user" `User` row persists by design.

### Prerequisites guard

The session-scoped `_require_e2e_prerequisites` fixture skips all e2e tests if any prerequisite above is not met.

### Seeding workflow

```
make generate-samples    →  tests/samples/generated/ (27 binary files)
make seed-e2e-db         →  tests/fixtures/e2e_db_manifest.json (collection: rag_e2e)
```

The seeding script runs the **real indexing pipeline** (chunking, contextual summaries, BM25 shadow table, embeddings) to ensure the eval corpus matches production behavior.

### Test categories

| Class | Purpose |
|---|---|
| `TestCompleteRAGFlow` | Query → retrieve → generate → response with keyword assertions |
| `TestRetrievalQuality` | Semantic retrieval returns topically correct source URLs |
| `TestAnswerQuality` | LLM answers reference corpus terms; out-of-scope queries don't hallucinate |
| `TestFollowUpQuestions` | Multi-turn conversation context carry-over |
| `TestStreamingEndpoint` | SSE event format (5 OpenAI v2 events) |
| `TestTimingAndPerformance` | Latency budgets (30s retrieval, 15s direct) |
| `TestEdgeCases` | Missing fields (422), Unicode, concurrent session isolation |
| `TestFeedbackEndpoint` | Thumbs up/down feedback submission and retrieval |
| `TestIndexedSampleRetrieval` | Index sample content, query by BM25 anchor phrase, verify retrieval |

### Non-deterministic assertion patterns

LLM output is non-deterministic. E2E assertions use:
- **Keyword checks** instead of exact text matching
- **Source URL prefix checks** (e.g., `/redes/`, `/trees/`) instead of exact URLs
- **Generous latency budgets** (30s for retrieval, 15s for direct) to account for API variability

### Data cleanup strategy

E2E tests create real rows in `conversations` and `feedback` tables. Cleanup is handled at two levels:

- **Session-scoped cleanup** (`_e2e_cleanup_db`): records the session start timestamp. On teardown, deletes all `feedback` rows whose `thread_id` matches a conversation created after the start time, then deletes all `conversations` created after the start time. This catches all rows created by any test in the session.
- **Per-test finalizer** (`TestIndexedSampleRetrieval`): tests that seed documents into `rag_e2e` register a `request.addfinalizer` that DELETEs those specific `langchain_id` rows from the collection table.

The "dev-user" `User` row created by `AUTH_DISABLED` persists across runs by design — it is reused on subsequent sessions via upsert.

`generate_title` is patched to return a static string in `e2e_client`, avoiding ~15 extra LLM calls per run.

---

## Evaluation Tests

The evaluation tier measures RAG quality using [Ragas](https://docs.ragas.io/) metrics against synthetic datasets. See [evaluation.md](evaluation.md) for the full architecture.

### Single-turn evaluation

- **Metrics**: Faithfulness (≥0.70), Answer Relevancy (≥0.65), Context Recall (≥0.60), Context Precision (≥0.55), Answer Correctness (≥0.50)
- **Dataset**: Silver Q&A pairs in `tests/fixtures/eval_dataset_silver.json`, generated by `scripts/generate_eval_dataset.py`
- **Collection**: `rag_eval` (seeded via real indexing pipeline)
- **Run**: `make run-eval` or `uv run pytest -m evaluation -v`

### Multi-turn conversation evaluation

- **Conversation-level metrics**: Topic Adherence (≥0.60), Goal Accuracy (≥0.55), Coherence (≥0.60), Tool Call Accuracy (≥0.55)
- **Per-turn metrics**: Turn Faithfulness (≥0.65), Turn Relevancy (≥0.60), Retrieval Degradation (≤0.15)
- **Custom LLM-as-judge**: Context Carryover (≥0.55), Coreference Resolution (≥0.50)
- **Dataset**: Multi-turn conversations in `tests/fixtures/eval_multiturn_dataset.json`, generated by `scripts/generate_multiturn_dataset.py` (5 conversation patterns: progressive deepening, topic drift, coreference chain, correction/clarification, comparative)
- **Collection**: Same `rag_eval` collection (stateless, no additional seeding)
- **Run**: included in `make run-eval` (single unified evaluation suite)

---

## Test Data Architecture

### Deterministic 25-document corpus

`tests/fixtures/sample_documents.py` provides 25 Spanish-language documents across 6 categories:

| Category | Count | Topic |
|---|---|---|
| `neural_networks` | 6 | Neural networks |
| `decision_trees` | 5 | Decision trees |
| `classical_methods` | 5 | Classical methods |
| `optimizadores` | 4 | Optimizers |
| `data_preparation` | 3 | Data preparation |
| `optimizers` | 2 | Optimizers |

### SHA256-based embedding generation

Each document gets a deterministic 1536-dim embedding built from a SHA256 hash of its `documentId`. Documents in the same category share a directional bias in the first 256 dimensions (via `category_offset * 0.3`), so cosine similarity clusters them by topic. The vectors are L2-normalized.

This means:
- Vector search results are **reproducible** across test runs
- Same-category documents are **closer** in embedding space
- No API calls are needed for unit/integration tests

### 9-topic sample content modules

`tests/samples/content/` contains 9 topic modules, each providing:
- `SMALL`, `MEDIUM`, `LARGE` text variants (for testing different document sizes)
- `TOPIC` and `TITLE` constants
- `BM25_ANCHOR_PHRASES` — phrases that appear verbatim and serve as deterministic retrieval signals

The `__init__.py` defines `SHARED_TERMS` — cross-topic phrases that appear in exactly two modules each (e.g., `"kernel gaussiano"` appears in `embeddings` and `feature_engineering`). These enable multi-document retrieval tests.

### Binary file generation

`tests/samples/generate.py` generates 27 test files (3 sizes × 9 formats):

| Format | Topic | Library |
|---|---|---|
| PDF | embeddings | fpdf2 |
| DOCX | model_evaluation | python-docx |
| PPTX | neural_architectures | python-pptx |
| XLSX | feature_engineering | openpyxl |
| HTML | gradient_descent | built-in |
| TXT | transfer_learning | built-in |
| MD | mlops_lifecycle | built-in |
| PNG | bias_variance | Pillow |
| ZIP | ensemble_methods | zipfile |

---

## Design Decisions

### Why surgical cleanup instead of TRUNCATE

TRUNCATE acquires an `ACCESS EXCLUSIVE` lock on the table, blocking concurrent reads and potentially interfering with other test processes. Surgical DELETE of only the rows a test inserted is safer and allows parallel test execution without lock contention.

### Why dedicated collections per test tier

E2E uses `rag_e2e`, evaluation uses `rag_eval`, and integration tests use `rag_int_test`. In langchain_postgres v2, each collection has its own table. This ensures:
- Tiers don't contaminate each other's data
- Production data is never at risk
- Each tier can be seeded and wiped independently

### Why real indexing pipeline for E2E / evaluation seeding

Inserting raw documents directly into pgvector would bypass chunking (`RecursiveCharacterTextSplitter`), contextual summary prefixes, BM25 shadow table population (`to_tsvector('spanish', ...)`), and RRF `langchain_id` alignment. The seeded corpus would have different retrieval characteristics than production.

### Why import-time mocking with reload

`rag_api` modules bind settings, models, and engines at import time. Patching after import has no effect. The `importlib.reload()` pattern in `async_client` ensures that patched constructors are called during module initialization. The reload order follows the dependency chain: `services.ai` → `database` → `services.chat` → `main`.

### Why deterministic embeddings

Real OpenAI embeddings are non-deterministic (floating-point variance across API calls) and cost money. SHA256-based embeddings are free, reproducible, and still cluster by category thanks to the bias offset — sufficient for testing retrieval logic without needing semantic accuracy.

---

## Known Coverage Gaps

### Endpoint coverage matrix

| Endpoint | Unit | Integration | E2E | Notes |
|---|---|---|---|---|
| `POST /chat/responses/` | Helper funcs only | -- | Yes | Need unit HTTP test |
| `POST /chat/responses/stream` | Event formatting only | -- | Yes | Need unit HTTP test |
| `GET /chat/responses/{id}` | -- | -- | Yes | Need unit HTTP test |
| `GET /chat/conversations/` | -- | -- | Yes | Need unit HTTP test |
| `GET /chat/conversations/{id}` | Yes (owner check) | -- | -- | Need e2e test |
| `PATCH /chat/conversations/{id}` | -- | -- | -- | **UNTESTED** |
| `GET /chat/conversations/{id}/items` | -- | -- | -- | **UNTESTED** |
| `POST /feedback/` | Schema only | Yes | Yes | Covered |
| `GET /feedback/{message_id}` | -- | -- | Yes | Need unit/integration |
| `GET /contents/{document_id}` | Yes | -- | -- | Covered (unit) |
| `GET /contents/findByCMS` | Yes | -- | -- | Covered (unit) |
| `POST /indexing/webhook` | Payload parsing + routing | Yes (enqueue + full webhook) | -- | Covered |
| `POST /indexing/enqueue` | Yes | Yes | -- | Covered |
| `GET /indexing/queue` | Yes | Yes | -- | Covered |
| `POST /indexing/queue/{job_id}/retry` | Yes | Yes | -- | Covered |

### Prioritized gaps

**High (zero coverage):**
- `PATCH /chat/conversations/{id}` — archival and title update
- `GET /chat/conversations/{id}/items` — message listing

**Medium (e2e-only, need lower-tier tests):**
- `POST /chat/responses/` — unit test for request validation, 422 errors, auth
- `GET /chat/responses/{id}` — unit test for 404, response schema
- `GET /chat/conversations/` — unit test for empty list, pagination

**Low (partial coverage):**
- Streaming error handling (LLM timeout mid-stream)
- Streaming multi-turn (follow-up question via SSE)

### Future improvements

- **CI pipeline integration** — run unit + integration on every PR, e2e on merge to main, evaluation on schedule
- **Contract tests** for CMS webhook payloads (ensure schema changes are caught early)
- **Snapshot testing** for SSE event format (detect unintended changes in streaming output)
- **Property-based testing** for RRF fusion edge cases (empty inputs, tie-breaking, score normalization)
- **Test coverage targets** and enforcement in CI
- **Flakiness tracking** for e2e tests (retry budget, statistical pass rate monitoring)
- **Load/performance testing tier** (concurrent users, throughput under sustained load)
- **Mutation testing** for critical retrieval logic (verify that tests actually catch bugs)
