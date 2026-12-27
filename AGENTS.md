# Guidance for coding agents

Self-hosted RAG API: FastAPI, LangGraph, PostgreSQL with pgvector. Start with
`docs/README.md`; `make help` lists the commands.

- Request flow: `routers/` → `dependencies.py` → `services/chat.py` (graph) → `services/ai.py`.
  Content flow: `routers/documents.py` → `services/documents.py` → queue → `services/indexing.py`.
- Models are created only in `services/ai.py`; vendor packages are imported only in
  `rag_api/providers/`.
- Importing app modules builds settings, engines and clients. In unit tests import them
  inside the test, after the fixtures in `tests/conftest.py`.
- Ways to verify tokens live in `rag_api/auth/`, one module each, chosen with `AUTH_PROVIDER`.
- The prompts in `services/chat.py` are used whenever Langfuse is off or unreachable. Keep
  them in step with any prompt edited in Langfuse.
- The router classifies what the user is doing, never the subject. When in doubt it must
  choose `retrieve`: refusing a legitimate question is the worse error.
- Hidden documents keep their chunks, so all four read paths filter on `available`
  (`docs/rag_architecture.md`, section 10). A new read path needs the filter too.
- Languages for keyword search are listed twice, in `indexing.py` and `chat.py`.
- Record measurements behind a design choice in `docs/decisions.md`. Any edit of the router
  prompt changes the search queries it writes: measure search again.
- `make seed-*`, `generate-*`, `run-e2e`, `run-eval*` and `run-benchmark-*` call the AI provider and cost money.
- Code, comments and docs in English.
