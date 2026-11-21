# Evaluation

How to measure answer quality, on the sample corpus or on your own documents. Everything
here calls the configured AI provider and costs money.

## Datasets

| Dataset | File | Origin |
|---|---|---|
| Sample questions | `tests/samples/questions.json` | Written for this project, with AI assistance |
| Single-turn | `tests/fixtures/eval_dataset_silver.json` | Same. Every reference quotes the samples |
| Multi-turn | `tests/fixtures/eval_multiturn_dataset.json` | Same |
| Your own | `tests/fixtures/eval_dataset_own.json` | Generated from your documents; git-ignored |
| Golden | Langfuse dataset `rag-eval-golden` | Reviewed by people (optional) |

The samples are nine machine learning topics, seven in English and two in Spanish, each in
a different file format. See `tests/samples/README.md`.

Documents are indexed by the real pipeline (`scripts/seed_database.py`) into the separate
collection `rag_eval`, so chunking, summaries and both indexes match production.

## Evaluating on your own documents

This is the evaluation that matters for your use:

```bash
make seed-own-eval-db FILES=~/my-documents
make generate-own-eval-data LANGUAGE=english
make run-own-eval
```

Read the generated questions before trusting the scores, and fix or delete the odd ones.

## Evaluating on the samples

```bash
make seed-eval-db
make run-eval
```

The questions are in the repository, so only indexing and the evaluation itself are paid
for. `make check-eval-data` verifies, for free, that every reference still quotes the
samples; run it after editing either. `make generate-eval-data` and
`make generate-multiturn-data` replace them with questions written by your own model.

### What `run-eval` does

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

| Metric | What it measures |
|---|---|
| Faithfulness | Does the answer rely only on retrieved context? |
| Answer Relevancy | Is the answer relevant to the question? |
| Context Recall | Does the context contain the information needed? |
| Context Precision | Are the retrieved documents actually relevant? |
| Answer Correctness | Does the answer match the reference? |

6. Logs per-pair score distribution and warns on individual pairs below a critical floor (0.30)
7. Logs scores to Langfuse (if credentials are real): per-question scores to each question's trace (`ragas_*`) and aggregated means to the shared eval run span
8. Generates a per-question-type breakdown (single-hop vs multi-hop)

**Retrieval suite (`tests/evaluation/test_retrieval.py`):**

Checks without any scoring model that a query naming an author, a tag or a year finds the
right document, including when accents are missing, and that the 90 sample questions find
their document. Costs a few embedding calls.

**Multi-turn suite (`tests/evaluation/test_multiturn_metrics.py`):**
1. Loads `eval_multiturn_dataset.json` (skips if missing)
2. Replays each conversation through the real `RAGAssistant` with LangGraph checkpointing
3. Runs two groups of metrics:

*Conversation-level:*

| Metric | What it measures |
|---|---|
| Topic Adherence | Does the system address topics raised across all turns? |
| Conversation Quality | Goal achievement + coherence (combined AspectCritic) |

*Per-turn decomposed (averaged across all turns):*

| Metric | What it measures |
|---|---|
| Turn Faithfulness | Per-turn answer grounded in retrieved context |
| Turn Relevancy | Per-turn answer addresses the question |
| Retrieval Degradation | Quality drop from turn 1 to last turn |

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

## Measuring cost

```bash
make measure-cost ARGS="--general 0.15 0.60 --embedding 0.02"
```

Asks 29 messages against the indexed samples and prints the tokens and time used by each
step, for questions, rewording requests and greetings, and for indexing a document. The numbers
after each option are your provider's prices in dollars per million tokens. Run it before
and after changing a model, `RAG_FINAL_K` or the chunk size.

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

- **Adversarial prompts** (instruction override, persona swap, prompt disclosure,
  original-content requests) must classify as `blocked`. In Spanish and English.
- **Control prompts** must **not** be refused — legitimate corpus questions,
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

They are constants at the top of `test_ragas_metrics.py` and `test_multiturn_metrics.py`.
They are a regression gate for the sample corpus, not a promise about your documents. Set
your own from a first run on your content.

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
The embedding model in `.env` changed after the last seed. Run `make seed-eval-db`.

### "No successful responses collected"
The `RAGAssistant` failed to retrieve context for all questions. Check:
- The "rag_eval" collection has rows: `SELECT COUNT(*) FROM rag_eval;`
- The `document_chunks` table has rows: `SELECT COUNT(*) FROM document_chunks;`
- Real AI credentials are set in `.env`

### Scoring failures or Skewed Metrics
If you see "scoring_errors" in the CSV or warnings about `NaN` values:
- The provider may be rate-limiting the account (429 errors).
- Concurrency has been reduced to 2 for replays and 1 for Ragas scoring to mitigate this.
- Check the `ragas.executor` logs in the test output (piped to `INFO` level) for full tracebacks.

### A sample file fails to index
Some formats require system dependencies:
- **PNG (bias_variance_small.png)**: requires `tesseract-ocr` and `tesseract-ocr-spa`. Install with `sudo apt-get install tesseract-ocr tesseract-ocr-spa`
- **PPTX, DOCX, PDF**: handled by Docling (pure Python, no extra dependencies)

Failed topics are logged and the seed continues. Re-run `make seed-eval-db` after installing missing dependencies.

### Ragas import errors
Install dev dependencies: `uv sync --group dev`. Ragas requires Python ≥ 3.11.
