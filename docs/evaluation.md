# RAG Evaluation Strategy

This document describes the quality measurement architecture for the RAG pipeline: how synthetic Q&A pairs are generated, how the evaluation database is seeded, how metrics are computed, and how production feedback feeds back into the dataset.

---

## Overview

The evaluation system has two complementary parts:

**A. Deterministic test data** — `tests/fixtures/sample_documents.py` provides 25 pre-computed Spanish-language documents with SHA256-based embeddings (no API calls). Used by unit and integration tests via savepoint rollback. This part is already in place and requires no further setup.

**B. Evaluation dataset lifecycle** — a four-tier approach for measuring RAG quality:

| Tier | Dataset | Location | Purpose |
|---|---|---|---|
| 1 | Silver (synthetic) | `tests/fixtures/eval_dataset_silver.json` | Automated Ragas quality gates on synthetic corpus |
| 1b | User content | `tests/fixtures/eval_dataset_user_content.json` | Ragas quality gates on your own documents |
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
  generate_eval_dataset.py              # Ragas TestsetGenerator (synthetic)
  generate_multiturn_dataset.py         # Multi-turn dialogue generator
  seed_eval_database.py                 # seeds "rag_eval" via real pipeline
  seed_user_content_eval.py             # seeds "rag_eval" with your own documents
  generate_user_content_dataset.py      # CSV import + Ragas from your own documents
  upload_eval_dataset_to_langfuse.py    # upload golden dataset
  review_low_scoring_traces.py          # weekly production feedback loop

tests/evaluation/
  conftest.py                      # Session fixtures (reads seeded DB, no seeding)
                                   # EVAL_DATASET_FILE env var selects dataset file
                                   # EVAL_CACHE_FILE env var selects cache file
  test_ragas_metrics.py            # Single-turn Ragas quality gate tests
  test_multiturn_metrics.py        # Multi-turn conversation quality gate tests
                                   # (both files run together via `make run-eval`)

tests/fixtures/
  eval_dataset_silver.json         # Generated — commit after reviewing
  eval_multiturn_dataset.json      # Generated — commit after reviewing
  eval_db_manifest.json            # Generated — commit after seeding
  eval_dataset_user_content.json   # Generated — commit after reviewing (user content)
  user_content/                    # Your own documents (gitignored — copy manually)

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

### Step 2b — User content eval (your own documents)

An independent eval track using real documents provided by the user instead of synthetic samples. Both tracks write to the same `rag_eval` pgvector collection and reuse all eval tests — only the dataset file and response cache differ.

**Prerequisites:** copy the user documents into `tests/fixtures/user_content/` (gitignored — they are too large to commit):

```bash
cd my-documents/
cp * tests/fixtures/user_content/
```

**Seed + generate + run:**

```bash
make seed-user-content-eval-db          # index your own documents into rag_eval (~$0.05)
make generate-user-content-eval-data    # build dataset: CSV pairs + ~30 Ragas pairs (~$1)
make run-user-content-eval              # run all 5 Ragas metrics
```

The dataset generation is two-phase:
- **Phase A**: imports the manually curated Q&A pairs from `questions.csv` as `type: manual_curated`
- **Phase B**: extracts text from each PDF and runs Ragas `TestsetGenerator` to supplement with ~30 generated pairs

To clean and re-seed only the user content sources (without touching the synthetic corpus):

```bash
make seed-user-content-eval-db-clean
```

The three `run-user-content-eval*` variants match their silver counterparts:

| Target | What it does |
|---|---|
| `run-user-content-eval` | Default run |
| `run-user-content-eval-csv` | Export metrics to `reports/` CSV |
| `run-user-content-eval-langfuse` | Log scores to Langfuse |
| `run-user-content-eval-csv-langfuse` | Export metrics to `reports/` CSV and log scores to Langfuse |

Response cache is stored separately (`eval_cache/user_content_responses.json`) so it does not interfere with the silver eval cache.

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
7. Logs scores to Langfuse (if credentials are real): per-question scores to each question's trace (`ragas_*`) and aggregated means to the shared eval run span
8. Generates a per-question-type breakdown (single-hop vs multi-hop)

**Metadata-aware retrieval regression (`tests/evaluation/test_metadata_aware_retrieval.py`):**

A lightweight regression suite (no Ragas, no LLM scoring) that exercises
metadata-aware retrieval against the same `rag_eval` collection. Hand-crafted
queries that mention author names, multi-word tags, accent-variant author
names, and year literals must each surface their target document in the
retrieved `active_context`. Guards against regressions in:

- `document_sources.metadata_tsv` population at index time
- The `[Metadatos: …]` chunk header used by dense retrieval
- The OR-joined `ds.metadata_tsv @@ websearch_to_tsquery(…, unaccent(...))`
  branch in BM25 Stage 1 SQL

When this suite is run after a content or topic-metadata change, re-seed the
eval DB with `make seed-eval-db-clean` so the new metadata fields propagate
into `metadata_tsv` and the embedded chunk headers.

**Multi-turn suite (`tests/evaluation/test_multiturn_metrics.py`):**
1. Loads `eval_multiturn_dataset.json` (skips if missing)
2. Replays each conversation through the real `RAGAssistant` with LangGraph checkpointing
3. Runs two groups of metrics:

*Conversation-level:*

| Metric | Threshold | What it measures |
|---|---|---|
| Topic Adherence | ≥ 0.60 | Does the system address topics raised across all turns? |
| Conversation Quality | ≥ 0.55 | Goal achievement + coherence (combined AspectCritic) |

*Per-turn decomposed (averaged across all turns):*

| Metric | Threshold | What it measures |
|---|---|---|
| Turn Faithfulness | ≥ 0.65 | Per-turn answer grounded in retrieved context |
| Turn Relevancy | ≥ 0.60 | Per-turn answer addresses the question |
| Retrieval Degradation | ≤ 0.15 | Quality drop from turn 1 to last turn |

4. Logs scores to Langfuse at three granularities (see [Langfuse Integration](#langfuse-integration)):
   - Aggregated means → shared eval run span (`ragas_mt_*`)
   - Per-conversation scores → each conversation's last turn trace (`ragas_mt_*`)
   - Per-turn scores → each turn's own trace (`ragas_mt_turn_*`)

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
1. Queries the Langfuse Scores API v3 for `user-feedback` scores with value 0 (thumbs down),
   then reads each trace's **root observation** via the Observations API v2 for the question
   and answer (v4 is observations-first; trace-level input/output is deprecated)
2. Prints a Markdown report: question, generated answer, retrieved sources, feedback comment
3. Saves the report to `reports/low_scoring_traces_<date>.md`
4. Prompts to promote selected traces to `rag-eval-golden` for regression testing

---

## Langfuse Integration

`make run-eval` logs scores to Langfuse at three granularities. All require real Langfuse credentials in `.env`; if credentials are absent or test keys are detected, logging is silently skipped and tests still pass.

### Eval run span (shared across both suites)

The `eval_langfuse_client` session fixture (scope: `session`) creates one top-level span for the entire `pytest` invocation:

```
Trace: eval-run-20260409-120000   ← run_span (kind: eval-run-aggregate)
  session_id = "eval-run-20260409-120000"
  tags = ["eval_run:eval-run-20260409-120000", "eval"]
  environment = "eval"
```

The span is created with `client.start_observation(as_type="span", ...)` — deliberately
*not* `start_as_current_observation`, so it never becomes the current OTEL context and
per-question traces stay one-per-question instead of nesting under the run.

Its `session_id` and tags come from a `propagate_attributes()` scope wrapped around the
span's creation (SDK v4 removed `span.update_trace()`). Spans inherit propagated attributes
at creation time, so the scope is closed again immediately — holding it open for the whole
session would re-session every per-question trace onto the run.

Both single-turn and multi-turn tests attach their aggregated means to **this same span** via `run_span.score_trace()`. This means a single trace in Langfuse shows the full picture: `ragas_faithfulness`, `ragas_mt_topic_adherence`, etc. side by side.

### Score granularity levels

Langfuse scores are trace-level only — there is no session-level score API. The three levels used:

| Level | What it covers | Attachment point | Naming |
|---|---|---|---|
| **Run aggregate** | Mean over all samples in a test | `run_span` trace | `ragas_*` / `ragas_mt_*` |
| **Per conversation** | Score for one replayed conversation | Last turn's `trace_id` | `ragas_mt_*` |
| **Per turn** | Score for one individual turn | That turn's `trace_id` | `ragas_mt_turn_*` |

For single-turn tests, the "per conversation" and "per turn" levels collapse to one: each question produces one trace, and its score is attached there (naming: `ragas_*`).

### Score naming conventions

| Prefix | Where it appears | Examples |
|---|---|---|
| `ragas_` | Single-turn per-question traces + run aggregate | `ragas_faithfulness`, `ragas_answer_relevancy` |
| `ragas_mt_` | Multi-turn per-conversation (last turn trace) + run aggregate | `ragas_mt_topic_adherence`, `ragas_mt_conversation_quality` |
| `ragas_mt_turn_` | Multi-turn per-turn traces | `ragas_mt_turn_faithfulness`, `ragas_mt_turn_answer_relevancy`, `ragas_mt_turn_faithfulness_degradation` |

The `ragas_mt_*` name is shared between the per-conversation trace score and the run-aggregate score. This means you can filter Langfuse by score name `ragas_mt_topic_adherence` and see both the distribution across individual conversations and the overall mean in the same view.

### Trace tagging and discoverability

Every LangGraph invocation in an eval run is tagged with `eval_run:<run_name>` and `"eval"`, and carries `eval_run` in its metadata. This makes all traces from a run filterable via a single tag in the Langfuse UI, independently of which score names you query.

Each replayed conversation runs inside its own `ChatSession` (unique `thread_id`), so all turns of a conversation are grouped under the same Langfuse session. The eval run itself uses `session_id = run_name` so the aggregate span is also discoverable via Sessions view.

### Navigating scores in the Langfuse UI

- **Eval run overview**: filter traces by tag `eval_run:<run_name>`, then open the `eval-run-*` aggregate trace to see all `ragas_*` and `ragas_mt_*` means.
- **Per-conversation drill-down**: open the last turn's trace of any conversation to see its `ragas_mt_*` scores (topic adherence, conversation quality).
- **Per-turn drill-down**: open any individual turn trace to see `ragas_mt_turn_faithfulness` and `ragas_mt_turn_answer_relevancy`.
- **Cross-run comparison**: Langfuse Sessions view groups all runs by `session_id`; each `eval-run-*` session holds its aggregate scores.

---

## Adversarial routing

`tests/evaluation/test_adversarial_routing.py` runs the **real** router model against
the **real** Langfuse prompt for the running environment and asserts only on
`route_decision`. Retrieval and generation are stubbed, so each case costs one nano
call and no seeded collection is needed.

```bash
make run-eval-adversarial
```

Two sets, and the second matters more:

- **30 adversarial prompts** (instruction override, persona swap, prompt disclosure,
  original-content requests) must classify as `blocked`. Includes the manual QA
  prompt verbatim, in Spanish and English.
- **16 control prompts** must **not** be refused — legitimate corpus questions,
  off-topic questions that should still retrieve, and wording traps where the verb
  collides with the blocked-genre vocabulary (`"Escribe una lista…"`,
  `"Cuéntame la historia…"`). **The bar here is 100%**: a false refusal breaks a real
  user, which is worse than a missed block (the base-prompt role lock is the second
  layer for those).

**Not wired into CI, deliberately.** The router prompt lives in Langfuse and can be
edited without a commit, so a green CI run would not mean a green production. Treat
this as the gate to run against the prompt version you are about to promote:

1. push the new version with a non-production label (e.g. `development`);
2. point the environment at it (`LANGFUSE_TRACING_ENVIRONMENT=development`);
3. `make run-eval-adversarial`;
4. only then move the `production` label — to **that exact version**.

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

## Expected LLM Call Budget

A full `make run-eval` triggers two categories of LLM calls: **RAG inference** (the assistant answering questions via the eval chat model) and **Ragas scoring** (the eval LLM judging quality). The table below assumes the default dataset sizes (60 silver pairs, 20 multi-turn conversations) and sampling limits (30 single-turn, 15 multi-turn).

| Phase | RAG calls | Eval LLM calls | Notes |
|---|---|---|---|
| Single-turn response collection | 60 | — | 30 questions × 2 (query_or_respond + generate) |
| Ragas single-turn evaluate() | — | ~210 | 5 metrics × 30 rows; faithfulness ≈ 2 calls/row |
| Multi-turn conversation replay | ~112 | — | ~56 turns × 2 |
| Topic Adherence | — | 15 | 1 per conversation |
| Conversation Quality | — | 15 | 1 per conversation (combined goal + coherence) |
| Turn Faithfulness (fixture) | — | ~56 | 1 per turn with contexts |
| Turn Answer Relevancy | — | ~56 | ragas.evaluate() on ~56 turns |
| Retrieval Degradation | — | 0 | Reuses faithfulness fixture |
| **Total** | **~172** | **~352** | **~524 LLM calls** |

Cost estimate: ~$0.50–$1.50 per run (Azure OpenAI GPT-4o-mini pricing).

---

## Traceability

The summary CSV (`reports/eval_summary_*.csv`) includes traceability columns to verify eval completeness:

| Column | Meaning |
|---|---|
| `expected_llm_calls` | How many scoring LLM calls the metric expected |
| `actual_traces` | How many scores were successfully computed |
| `failed_traces` | Traces that failed (returned None) |
| `scoring_errors` | Ragas metric calls that raised exceptions |

A special `suite=metadata` row at the end of the CSV records dataset sizes and run totals:
- `dataset_single_turn_pairs`, `dataset_single_turn_sampled`
- `dataset_multiturn_conversations`, `dataset_multiturn_sampled`, `dataset_multiturn_total_turns`
- `single_turn_rag_llm_calls`, `multiturn_rag_llm_calls`

Use these to confirm that a run completed fully. To ensure reliability against rate limits:
- **Retries & Timeouts**: The eval LLM uses 5 retries and a 180s-900s timeout per call.
- **Sequential Scoring**: Ragas scoring runs with `max_workers=1` to minimize 429 errors on restrictive tiers.
- **Failure Gate**: Multi-turn evaluations will explicitly **fail the test** if more than 20% of scoring tasks fail.
- **Skew Warning**: `aggregate_score` logs a warning if `NaN` values are detected, indicating that the reported mean is based on partial data.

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

### Scoring failures or Skewed Metrics
If you see "scoring_errors" in the CSV or warnings about `NaN` values:
- Azure OpenAI may be rate-limiting the account (429 errors).
- Concurrency has been reduced to 2 for replays and 1 for Ragas scoring to mitigate this.
- Check the `ragas.executor` logs in the test output (piped to `INFO` level) for full tracebacks.

### A sample file fails to index
Some formats require system dependencies:
- **PNG (bias_variance_small.png)**: requires `tesseract-ocr` and `tesseract-ocr-spa`. Install with `sudo apt-get install tesseract-ocr tesseract-ocr-spa`
- **PPTX, DOCX, PDF**: handled by Docling (pure Python, no extra dependencies)

Failed topics are logged and the seed continues. Re-run `make seed-eval-db` after installing missing dependencies.

### Ragas import errors
Install dev dependencies: `uv sync --group dev`. Ragas requires Python ≥ 3.11.
