# Testing

| Marker | Needs | Run with |
|---|---|---|
| `unit` | Nothing | `make test-unit` |
| `integration` | PostgreSQL with pgvector | `make test-integration` |
| `e2e` | The above and an AI provider | `make seed-e2e-db && make run-e2e` |
| `evaluation` | The above and generated datasets | see [evaluation.md](evaluation.md) |

CI runs the first two on every pull request. The other two cost money and depend on a live
service, so they are run by hand.

## Setup

A fresh clone runs the unit tests with no configuration: when there is no `.env`,
`tests/conftest.py` loads the dummy values in `tests/.env.test`.

For integration tests, start a database and create the tables:

```bash
docker run -d --name ragling-test -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=ragling_test pgvector/pgvector:pg18
uv run alembic upgrade head
```

Use a database of its own. Tests remove what they create, but they do commit.

## What each level covers

**Unit.** Importing the app creates database engines and AI clients, so tests replace those
through the fixtures in `tests/conftest.py`: `mock_chat_model`, `mock_router_model`,
`mock_embedding_model`, `mock_db_session_factory`, and `async_client` for the HTTP API.
Import app modules inside the test or fixture, after the replacements are in place.

**Integration.** Only the AI models are replaced.

| File | Covers |
|---|---|
| `test_documents_api.py` | Submitting, replacing, hiding and deleting documents; the queue, crashes and races; keyword search over what was indexed |
| `test_hybrid_search_db.py` | Keyword search and rank fusion on the sample documents |
| `test_graph_flows.py` | Every path through the conversation graph |
| `test_api_graph.py`, `test_memory.py`, `test_feedback_integration.py` | The HTTP API over a real graph |
| `test_vector_store.py`, `test_db_models.py`, `test_langfuse.py` | Vector index, tables and tracing |

`tests/fixtures/sample_documents.py` has 25 short documents in Spanish and English with
fixed fake embeddings, so similarity results are repeatable.

**End to end.** Real models against the `rag_e2e` collection. Assertions are loose, because
model output varies.

**Benchmark.** Compares search and answer settings on 80 harder documents. It is a set of
scripts, not tests: see [evaluation.md](evaluation.md#benchmark).

## Conventions

- A bug fix comes with a test that fails without it.
- Give rows created by integration tests a unique prefix and delete them by that prefix.
  Never truncate a table.
- Do not import vendor AI packages outside `rag_api/providers/`.
