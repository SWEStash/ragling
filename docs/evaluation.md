# RAG Evaluation Strategy

This document describes the quality measurement architecture for the RAG pipeline: how synthetic Q&A pairs are generated, how the evaluation database is seeded, how metrics are computed, and how production feedback feeds back into the dataset.

---

## Overview

The evaluation system has two complementary parts:

**A. Deterministic test data** — `tests/fixtures/sample_documents.py` provides 25 pre-computed Spanish-language documents with SHA256-based embeddings (no API calls). Used by unit and integration tests via savepoint rollback. This part is already in place and requires no further setup.

**B. Evaluation dataset lifecycle** — a three-tier approach for measuring RAG quality:

| Tier | Dataset | Location | Purpose |
|---|---|---|---|
| 1 | Silver (synthetic) | `tests/fixtures/eval_dataset_silver.json` | Automated Ragas quality gates |
| 2 | Golden (curated) | Langfuse dataset `rag-eval-golden` | Human-reviewed regression baseline |
| 3 | Production-derived | Langfuse traces with negative feedback | Continuous improvement signal |

---

## Architecture Decisions

### Why the real indexing pipeline must run for evaluation

The eval DB is seeded via `scripts/seed_eval_database.py`, which calls the **real** `IndexingService.process_job()`. This is intentional:

1. **Chunking**: `RecursiveCharacterTextSplitter` with tiktoken (512 tokens, 50 overlap)
2. **Contextual summary prefix**: Each chunk gets its source summary prepended before embedding — this changes what semantics pgvector captures
3. **BM25 shadow table**: `document_chunks.content_tsv` is built by `to_tsvector('spanish', ...)` inside PostgreSQL — the BM25 stage of the hybrid retriever depends on this
4. **RRF alignment**: The `langchain_id` in the langchain collection table `Settings().VECTORSTORE_COLLECTION_NAME` and the `id` in `document_chunks` must match for the hybrid retriever to fuse results correctly

Inserting raw documents directly into the vector store would bypass all of these steps and produce an eval corpus whose retrieval behavior does not match production.

### Isolated "rag_eval" collection

The eval DB uses a dedicated pgvector collection (`rag_eval`) so it never interferes with production data (e.g. `rag_documents`) or integration test data (`rag_int_test`). Both collections live in the same PostgreSQL instance (one DB per environment).

In langchain_postgres v2, each collection has its own table `Settings().VECTORSTORE_COLLECTION_NAME` — there is no shared `langchain_pg_collection` registry table as in v1. Isolation is enforced at two levels:

- **Dense search**: `PGVectorStore` is bound to the `rag_eval` table — queries never touch the production collection.
- **BM25 search** (defense-in-depth): `_bm25_search` JOINs `document_sources` and filters by `pgvector_table_name = 'rag_eval'`. The `IS NULL` fallback preserves backward compatibility with rows created before migration `0007`. This prevents cross-collection contamination even if `document_chunks` IDs were to collide.

Each environment (development, production) has a single database; there are no `POSTGRES_TEST_*` dual-env vars. The database URL is always read from `Settings().DATABASE_URI`.

### Seeded state as a file

`tests/fixtures/eval_db_manifest.json` records the seeded state (embedding model, timestamp, chunk counts per topic). The evaluation test suite reads this file and skips gracefully if the manifest is missing or stale. This makes the eval suite safe to run in CI without accidentally hitting real services.

---

## File Map

```
scripts/
  generate_eval_dataset.py         # Ragas TestsetGenerator
  generate_multiturn_dataset.py    # Multi-turn dialogue generator
  seed_eval_database.py            # seeds "rag_eval" via real pipeline
  upload_eval_dataset_to_langfuse.py  # upload golden dataset
  review_low_scoring_traces.py     # weekly production feedback loop

tests/evaluation/
  conftest.py                      # Session fixtures (reads seeded DB, no seeding)
  test_ragas_metrics.py            # Single-turn Ragas quality gate tests
  test_multiturn_metrics.py        # Multi-turn conversation quality gate tests
                                   # (both files run together via `make run-eval`)

tests/fixtures/
  eval_dataset_silver.json         # Generated — commit after reviewing
  eval_multiturn_dataset.json      # Generated — commit after reviewing
  eval_db_manifest.json            # Generated — commit after seeding

Makefile                           # Convenience targets
```

---

## Workflow

### Step 0 — Generate sample binary files (once)

The eval DB seed needs actual binary files (PDF, DOCX, HTML, etc.) that the indexing pipeline can parse:

```bash
make generate-samples
# Generates 27 files in tests/samples/generated/
# (3 sizes × 9 formats: PDF, DOCX, PPTX, XLSX, HTML, TXT, MD, PNG, ZIP)
```

### Step 1 — Seed the evaluation database (once, or when content/model changes)

```bash
make seed-eval-db
```

This script:
1. Starts a local HTTP server serving files from `tests/samples/generated/`
2. Patches `fetch_cms_content` to return controlled metadata for each topic
3. For each of the 9 sample topics (SMALL file), creates an `IndexingQueue` job and calls `IndexingService.process_job()` — same code path as production
4. All pipeline steps run unmodified: Docling parses the file, text is chunked and summarized, embeddings are generated via Azure OpenAI, rows are inserted into `langchain_pg_embedding` and `document_chunks`
5. Writes `tests/fixtures/eval_db_manifest.json`

Cost: ~$0.01 (embedding 9 small files, ~2–5 chunks each).

**Re-run when:**
- Sample content files change (re-run `make generate-samples` first)
- The embedding model changes (the manifest checksum will cause the eval suite to skip until re-seeded)
- Chunking parameters change

```bash
# Full wipe and re-seed
make seed-eval-db-clean
```

### Step 2 — Generate evaluation datasets (once, or when corpus changes)

The unified evaluation suite uses **two** datasets — both must be generated before `make run-eval`:

```bash
make generate-eval-data         # single-turn silver Q&A pairs (~$2)
make generate-multiturn-data    # multi-turn conversations (~$0.50)
```

Or run all corpus + DB + dataset preparation in one shot:

```bash
make eval-prepare
# = generate-samples + seed-eval-db + generate-eval-data + generate-multiturn-data
```

**Single-turn (`generate-eval-data`)** uses [Ragas TestsetGenerator](https://docs.ragas.io/en/latest/getstarted/testset_generation/) on the MEDIUM-size sample content (richer text than the SMALL files used for seeding):

- Loads 9 Spanish-language content modules as LangChain Documents
- Generates 60 pairs with `simple`, `multi_context`, and `reasoning` question types
- Saves to `tests/fixtures/eval_dataset_silver.json`

**Multi-turn (`generate-multiturn-data`)** uses a two-phase LLM pipeline to generate realistic multi-turn dialogues grounded in the same corpus:

- **Phase A (Arc Planning)**: 1 LLM call per conversation — plans topic progression, expected retrieval behavior, coreference targets
- **Phase B (Turn Generation)**: 1 LLM call per turn — generates user message and reference answer grounded in corpus excerpts
- **Phase C (Validation)**: reference contexts are validated against actual corpus text
- Produces 20 conversations (4 per pattern, ~80 turns total) across 5 patterns:

| Pattern | Turns | What it tests |
|---|---|---|
| Progressive Deepening | 3–4 | Context carryover, retrieval refinement |
| Topic Drift + Callback | 4–5 | Long-range context, topic switching |
| Coreference Chain | 3–4 | Pronoun/reference resolution across turns |
| Correction / Clarification | 3 | Error recovery, context update |
| Comparative | 3–4 | Cross-topic retrieval, information accumulation |

Saves to `tests/fixtures/eval_multiturn_dataset.json`.

**After generation:** review both files, edit `reference` answers if needed, then commit them.

### Step 3 — Run quality gate tests

```bash
make run-eval
# or:
uv run pytest -m evaluation -v
```

A single `run-eval` invocation runs **both** the single-turn and multi-turn test suites — they share the same `rag_eval` collection, fixtures, and pytest marker. Each suite skips individually if its dataset file is missing.

**Single-turn suite (`tests/evaluation/test_ragas_metrics.py`):**
1. Loads `eval_dataset_silver.json` (skips if missing)
2. Verifies the eval DB manifest matches the current embedding model (skips if stale)
3. For each of 30 sampled Q&A pairs, invokes the real `RAGAssistant` against the `rag_eval` collection
4. Collects (question, answer, retrieved contexts, ground truth)
5. Runs five Ragas metrics and asserts minimum thresholds:

| Metric | Threshold | What it measures |
|---|---|---|
| Faithfulness | ≥ 0.70 | Does the answer rely only on retrieved context? |
| Answer Relevancy | ≥ 0.65 | Is the answer relevant to the question? |
| Context Recall | ≥ 0.60 | Does the context contain the information needed? |
| Context Precision | ≥ 0.55 | Are the retrieved documents actually relevant? |
| Answer Correctness | ≥ 0.50 | Does the answer match the ground truth? |

6. Logs per-pair score distribution and warns on individual pairs below a critical floor (0.30)
7. Logs scores to a Langfuse experiment run (if credentials are real)
8. Generates a per-question-type breakdown (single-hop vs multi-hop)

**Multi-turn suite (`tests/evaluation/test_multiturn_metrics.py`):**
1. Loads `eval_multiturn_dataset.json` (skips if missing)
2. Replays each conversation through the real `RAGAssistant` with LangGraph checkpointing
3. Runs three groups of metrics:

*Conversation-level (Ragas native multi-turn):*

| Metric | Threshold | What it measures |
|---|---|---|
| Topic Adherence | ≥ 0.60 | Does the system address topics raised across all turns? |
| Goal Accuracy | ≥ 0.55 | Did the conversation achieve the user's information goal? |
| Coherence | ≥ 0.60 | Non-contradictory, builds on prior context? |
| Tool Call Accuracy | ≥ 0.55 | Correct retrieval decisions (retrieve vs reuse)? |

*Per-turn decomposed (averaged across all turns):*

| Metric | Threshold | What it measures |
|---|---|---|
| Turn Faithfulness | ≥ 0.65 | Per-turn answer grounded in retrieved context |
| Turn Relevancy | ≥ 0.60 | Per-turn answer addresses the question |
| Retrieval Degradation | ≤ 0.15 | Quality drop from turn 1 to last turn |

*Custom LLM-as-judge:*

| Metric | Threshold | What it measures |
|---|---|---|
| Context Carryover | ≥ 0.55 | Uses prior turns' info without redundant retrieval |
| Coreference Resolution | ≥ 0.50 | Resolves pronouns/references to earlier entities |

4. Logs all multi-turn scores to Langfuse with `ragas_mt_` prefix
5. Generates a per-pattern breakdown (informational, never fails)

**The eval suite is stateless**: it never seeds or cleans the database.

### Step 4 — Upload to Langfuse golden dataset (optional)

```bash
uv run python scripts/upload_eval_dataset_to_langfuse.py
# or:
make upload-eval-langfuse
```

Uploads the silver pairs to Langfuse as dataset `rag-eval-golden`. Idempotent — duplicates are skipped. Human reviewers can edit `expected_output.answer` directly in the Langfuse UI.

### Step 5 — Weekly production feedback loop (ongoing)

```bash
uv run python scripts/review_low_scoring_traces.py
# or for the past 14 days:
uv run python scripts/review_low_scoring_traces.py --days 14
```

This script:
1. Queries Langfuse for traces with user feedback score = 0 (thumbs down)
2. Prints a Markdown report: question, generated answer, retrieved sources, feedback comment
3. Saves the report to `reports/low_scoring_traces_<date>.md`
4. Prompts to promote selected traces to `rag-eval-golden` for regression testing

---

## Quality Thresholds

The current thresholds are deliberately conservative for the initial evaluation:

| Metric | Threshold | Rationale |
|---|---|---|
| Faithfulness | 0.70 | Hallucination prevention is critical for a document assistant |
| Answer Relevancy | 0.65 | Slightly relaxed — the assistant should say "I don't know" rather than hallucinate |
| Context Recall | 0.60 | A lower bar initially; improve retrieval before tightening |
| Context Precision | 0.55 | Complements recall — measures whether retrieved docs are actually relevant |
| Answer Correctness | 0.50 | Conservative start — direct factual accuracy vs ground truth |

**Tighten thresholds** as the corpus grows and retrieval improves. Edit the constants at the top of `tests/evaluation/test_ragas_metrics.py`.

---

## CI Integration

The evaluation suite is **not** part of the default CI run — it requires real AI credentials and a seeded DB, making it unsuitable for every PR.

Recommended CI strategy:
- `pytest -m "not evaluation and not e2e"` — runs on every PR (fast, no external services)
- `make run-eval` — runs in a scheduled job (single-turn + multi-turn metrics, e.g. weekly)

---

## Troubleshooting

### "Eval DB not seeded"
Run `make seed-eval-db`. Check that sample files exist with `ls tests/samples/generated/`.

### "Seeded with a different embedding model"
The embedding model in `.env` changed after the last seed. Run `make seed-eval-db-clean`.

### "No successful responses collected"
The `RAGAssistant` failed to retrieve context for all questions. Check:
- The "rag_eval" collection has rows: `SELECT COUNT(*) FROM rag_eval;`
- The `document_chunks` table has rows: `SELECT COUNT(*) FROM document_chunks;`
- Real AI credentials are set in `.env`

### A sample file fails to index
Some formats require system dependencies:
- **PNG (bias_variance_small.png)**: requires `tesseract-ocr` and `tesseract-ocr-spa`. Install with `sudo apt-get install tesseract-ocr tesseract-ocr-spa`
- **PPTX, DOCX, PDF**: handled by Docling (pure Python, no extra dependencies)

Failed topics are logged and the seed continues. Re-run `make seed-eval-db` after installing missing dependencies.

### Ragas import errors
Install dev dependencies: `uv sync --group dev`. Ragas requires Python ≥ 3.11.
