# Documentation

Developer and operator documentation.

| Doc | Audience | What's in it |
|---|---|---|
| [operations.md](operations.md) | Everyone | Installing, configuring, loading documents, backups, upgrades and troubleshooting |
| [rag_architecture.md](rag_architecture.md) | Devs, architects | LangGraph topology, state schema, each node, hybrid retrieval + RRF, active-context pool, provider abstraction, full tuning-config table |
| [decisions.md](decisions.md) | Devs, architects | Why search, routing and answers work as they do, with the measurements for and against |
| [indexing.md](indexing.md) | Devs | Indexing data model, worker loop, loaders (OCR/PDF/HTML), chunking, BM25 shadow + `metadata_tsv`, config |
| [providers.md](providers.md) | Everyone | Choosing, mixing and adding AI providers |
| [security.md](security.md) | Devs, ops | Auth mechanisms (JWT / service key / M2M), authorization, rate limiting, input validation, CORS, pre-prod checklist, known limitations |
| [testing.md](testing.md) | Devs | Four-tier test pyramid, fixtures, patterns, endpoint coverage matrix, test-data architecture |
| [evaluation.md](evaluation.md) | Devs | Ragas evaluation lifecycle, dataset generation, seeding, Langfuse integration, thresholds, results and what a run costs |
| [observability_backend.md](observability_backend.md) | Devs | How to add a feedback/observability backend (protocol pattern, step-by-step) |

## Diagrams

C4 + runtime PlantUML sources live under [`diagrams/`](diagrams/). Render with the `plantuml` CLI or the VS Code PlantUML extension. PNGs are not committed.

```bash
plantuml docs/diagrams/*.puml          # outputs PNGs alongside the .puml files
```

| Diagram | Level | Shows |
|---|---|---|
| [`c1-context.puml`](diagrams/c1-context.puml) | C4 L1 | The RAG API and its callers/externals (frontend, trusted backend, content client, LLM, Langfuse) |
| [`c2-container.puml`](diagrams/c2-container.puml) | C4 L2 | FastAPI app, indexing worker, RAG graph, pgvector DB, optional Redis |
| [`c3-component.puml`](diagrams/c3-component.puml) | C4 L3 | Routers, dependencies, services (ai/chat/indexing/auth/feedback/rate_limit), database layer |
| [`runtime-rag-query.puml`](diagrams/runtime-rag-query.puml) | Runtime | The adaptive query graph: route → casual / sufficient / retrieve → RRF → generate |
| [`runtime-indexing.puml`](diagrams/runtime-indexing.puml) | Runtime | API → queue → worker → load/chunk/embed → dense + BM25 store |

## Suggested reading order for a new dev

1. [`README.md`](../README.md) and [`operations.md`](operations.md) — what the service is and how to run it
2. [`rag_architecture.md`](rag_architecture.md) — the retrieval graph and tuning knobs
3. [`indexing.md`](indexing.md) — how content becomes searchable
4. [`security.md`](security.md) — auth and hardening
5. [`testing.md`](testing.md) and [`evaluation.md`](evaluation.md) — how to verify changes and measure quality

## Documentation sources of truth

Some reference tables mirror code and must be updated **in the same change** as the code:

| Doc content | Source of truth |
|---|---|
| Tuning-config defaults (`RAG_*`, `INDEXING_*`) in `rag_architecture.md`, `indexing.md`, `README.md`, `.env.example` | `rag_api/config.py` (`Settings`) |
| API endpoint tables in `README.md` | `rag_api/routers/*` decorators + `base.py` prefixes |
| LangGraph node names in `diagrams/runtime-rag-query.puml` | `rag_api/services/chat.py` (`RAGAssistant`) |
| Python version in `README.md` | `pyproject.toml` / CI image |

When you change one of the source files above, grep the docs for the old value and update it.
