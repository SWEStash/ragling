# Developer Guide: Indexing Pipeline

## 1. Overview

The indexing pipeline ingests content from CMS into a dual-store retrieval system:
**pgvector** for dense (embedding-based) search, and a **BM25 shadow table** for sparse
(keyword-based) search. Both stores are populated from the same chunking run, allowing
the RAG query pipeline (see `docs/rag_architecture.md`) to run hybrid retrieval.

The pipeline is driven by a persistent job queue. CMS sends a signed webhook
(HMAC-SHA256 over the body, header `X-CMS-Signature` + `X-API-Key`) whenever
a `content` entry changes; the webhook enqueues a job; a background worker
claims and processes it. Each processed document becomes a `DocumentSource` row
with many `DocumentChunk` shadow rows.

The webhook is fired from a CMS lifecycle hook
(`lifecycles`),
not from an admin-UI webhook entry. Signature verification
(`CMS_WEBHOOK_SECRET`) is required in production — see
`docs/security.md` §2.5.

---

## 2. Data Model

Four tables form the indexing domain (`rag_api/models/db.py`):

| Table | Purpose |
|-------|---------|
| `EmbeddingModel` | Catalog of embedding model deployments. A partial-unique index enforces at most one active model (`is_active = True`). |
| `DocumentSource` | One row per `(source_type, source_id, language)`. `language` is the CMS locale (e.g. `"es"`, `"en"`) — used as the identity key for deduplication and change detection only, **not** for stemming or search. Holds an `available` boolean mirroring the CMS `available` flag (see §11), the SHA-256 content hash, and a `metadata_` JSONB column with `"summary"` (written back from CMS after indexing), `"language"` (CMS locale copy), and `"content_language"` (LLM-detected actual content language — see §8). |
| `DocumentChunk` | Shadow row per chunk. `id` matches the `langchain_id` in the pgvector table. `content_tsv` is a pre-computed `TSVECTOR` used for BM25 candidate retrieval. |
| `IndexingQueue` | Job queue with a status machine: `pending → processing → completed/failed`. Supports exponential backoff and a cooldown guard. |

**Key relationships:**

- `DocumentSource → DocumentChunk` (CASCADE DELETE): deleting a source removes all its chunks.
- `EmbeddingModel → DocumentSource`: each source records which embedding model was used; a mismatch triggers re-embedding on next index.
- `DocumentChunk.id` is a logical reference to the pgvector table — **no foreign key** — so that `PGVectorStore` can manage its own schema independently.

---

## 3. Entry Points

| Trigger | Path | `skip_cooldown` |
|---------|------|-----------------|
| CMS webhook | `POST /api/v1/indexing/webhook` → `IndexingService.enqueue_document()` | `False` |
| Manual enqueue | `POST /api/v1/indexing/enqueue`, explicit operator call | `True` |
| Reconciliation | `scripts/reconcile_availability.py` (see §11) | `True` |

The **cooldown guard** (default 3600 s, `INDEXING_POST_INDEX_COOLDOWN_SECONDS`) silently
drops webhook-triggered re-enqueues that arrive within the window after a successful index.
This prevents an infinite loop: the pipeline writes `indexed_at`/`resumen` back to CMS
after indexing, which would otherwise fire another webhook → re-index cycle.

`skip_cooldown=True` bypasses the guard so deliberate manual triggers are never silently
dropped. `delete` and `disable` bypass it unconditionally — both express intent to
withdraw content, and dropping one would leave it retrievable with no webhook to retry
(see §11).

---

## 4. Worker Loop (`IndexingService.run_worker`)

The worker is started as a background `asyncio` task during app lifespan
(`rag_api/main.py`). It runs continuously:

1. **Claim** the next `pending` job with `SELECT … FOR UPDATE SKIP LOCKED` — atomically
   marks it as `processing`. Safe for future multi-worker deployments.
2. **Dispatch** on `operation`: `index`/`reindex` → `_handle_index`, `disable` →
   `_handle_disable`, `delete` → `_handle_delete`. Any other value raises, so it goes
   through the normal retry/`failed` path instead of silently indexing.
3. **On success**: mark `completed`.
4. **On failure**: roll back the aborted transaction, then write the error and either:
   - Mark `failed` if `attempts >= max_attempts`, or
   - Re-schedule `pending` with **exponential backoff**: `5^attempts` minutes
     (5 min, 25 min, 125 min, …).
5. **When queue drains**: call `vector_store.areindex()` to rebuild IVFFlat centroids so
   newly added embeddings are well-clustered for ANN search. A failure here is logged
   and skipped; the usual cause is a too-low `maintenance_work_mem` (see §12.3).
6. **Sleep** for `INDEXING_WORKER_POLL_INTERVAL` (default 5.0 s) when idle.

Each job runs inside its own database session (created inside the loop) to avoid
long-lived transactions.

---

## 5. Source Loading — Two-Tier Chain

`_load_source(url, settings)` routes each source URL to the appropriate loader:

| Condition | Handler | Notes |
|-----------|---------|-------|
| YouTube URL (youtu.be / youtube.com) | `_fetch_youtube_transcript` | Priority order: manual ES → auto ES → manual EN → auto EN |
| `.zip` / `.rar` extension | `_load_compressed` | Extracts archive, loads each supported file with Docling, attributes all docs to the archive URL |
| URL starts with `CMS_URL` | `_load_cms_file` | Downloads with `Bearer` token, then passes to Docling |
| Everything else (external URL) | Two-tier fallback | See below |

**Two-tier fallback for external URLs:**

1. **Docling** (primary) — handles PDF, DOCX, PPTX, XLSX, HTML, images (with OCR via
   Tesseract). Exports to Markdown.
2. **BeautifulSoup** (fallback, web-eligible only) — fires when Docling returns thin or
   no content (`< INDEXING_MIN_CONTENT_CHARS` total chars). Strips `script/style/nav/
   header/footer` before extraction.

**Binary document types** (`.pdf`, `.docx`, `.pptx`, `.xlsx`, `.txt`, `.md`, images)
never fall back to BeautifulSoup — they raise immediately if Docling fails, because those
loaders cannot parse binary formats.

### Browser request headers for external fetches

Every fetch of an **external** URL sends the shared `_BROWSER_HEADERS` (a current
desktop-Chrome `User-Agent` plus the `Accept` / `Accept-Language` headers a real browser
sends). This applies to `_download_to_temp` (Docling tier), `_fetch_web_page`
(BeautifulSoup tier), `_load_plain_text`, and `_load_compressed`. CMS-hosted files
keep their `Bearer`-token request (the token is added alongside the browser headers in
`_load_compressed`).

**Why:** many sites are fronted by a WAF/CDN that returns **`403 Forbidden`** to requests
with no `User-Agent` or an obvious bot UA. Crucially, the `Accept` / `Accept-Language`
headers are also load-bearing — some WAFs `403` an `httpx` request even with a browser UA
if those headers are absent (a plain `curl`, which always sends its own `Accept`, can be
misleading when debugging). Sending the full browser header set makes legitimate public
pages retrievable.

**Limitation:** this only defeats simple header-based filtering. A full Cloudflare
JS/"I'm Under Attack" challenge (a `503` interstitial, or a `200` whose body is a
challenge page) needs a real browser engine and is **not** handled by this fetch path.

---

## 6. `_handle_index` Step-by-Step

All steps run inside a single database session. Steps 1–13 are transactional; the commit
after step 13 starts the cooldown window.

| Step | What happens | Why |
|------|-------------|-----|
| 1 | Fetch full entry from CMS (always — ignore webhook payload content) | Webhook payload may be partial; canonical data lives in CMS |
| 1b | If the entry is **not available**, delegate to `_handle_disable` and return | CMS is authoritative, so this also covers manual `/enqueue` and `reindex_all.py`, which never see a payload. Runs before any source is loaded, so an unavailable entry costs no downloads, summaries or embeddings |
| 2 | Load all sources in parallel (`asyncio.gather`, `return_exceptions=True`) | Partial failure: one bad source doesn't abort the rest |
| 3 | Compute SHA-256 of sorted `page_content` strings | Sort is order-stable regardless of CMS `sources` ordering |
| 4 | Fetch or create `DocumentSource` | Upsert pattern — safe for first-time and re-index |
| 5 | Skip-unchanged path (hash + status + **`available`** + model match) | Avoids redundant re-embedding; still runs post-index CMS update. `available` is part of the condition because a hidden row keeps `status = "indexed"` — see §11 |
| 6 | Delete old chunks (`_delete_chunks`) | Cascade: `adelete` from pgvector + `DELETE` from `document_chunks` |
| 7 | Split with `RecursiveCharacterTextSplitter.from_tiktoken_encoder` | Token-based splits (cl100k_base, 512 tokens, 50 overlap) — see §7 |
| 8 | Generate per-source summaries in parallel | Each source summarized independently; failures are non-fatal (no prefix for that source) |
| 9 | Generate overall summary **and detect content language** from concatenated per-source summaries via `generate_summary_with_language()` | Single LLM call returns both `summary` and ISO 639-1 `language` code. Detected language falls back to CMS locale if the call fails or returns an unsupported code. See §8. |
| 10 | Build `contextualized_texts` — new `Document`s with `[Resumen: …]\n\n{chunk}` prefix | Contextual chunking — see §7 |
| 11 | `aadd_documents(contextualized_texts)` → returns `embedding_ids` | Prefix-enhanced vectors stored in pgvector |
| 12 | Upsert `DocumentSource` (title, hash, char_count, chunk_count, status, `available`, metadata_) | Reaching this step means CMS reported the entry as available, so the upsert also completes a re-enable |
| 13 | `_insert_document_chunks` with **original** `texts` (no prefix) | BM25 operates on clean keyword content — summary prefix would bias TF-IDF scores |
| *(flush + commit)* | Cooldown window begins here | CMS write-back fires after this point |
| 14 | `_update_cms_post_index` (try/except, non-fatal) + propagate `overall_summary` to `metadata_` | Non-fatal: indexing is already committed even if CMS is unreachable |

---

## 7. Chunking Design

### Token-based splitting

The embedding model (`text-embedding-3-small`) has an 8191-token context window.
Character-based splits produce chunks of wildly varying token counts (code vs. prose).
Token-based splits using `cl100k_base` — the same encoder as the embedding model —
guarantee consistent context-window usage per chunk.

**512 tokens / 50 overlap** is a widely-validated retrieval sweet spot. 50 tokens of
overlap preserve sentence continuity across boundaries without inflating storage.

### Contextual prefix (contextual chunking)

Chunks lose document-level context when split: a chunk about "the second phase" gives the
embedding model no signal about whether the document is about optimization, evaluation, or
something else.

The pipeline prepends two structured headers before embedding:

```
[Metadatos: Título: … | Autores: … | Etiquetas: … | Fecha: …]
[Resumen: <source summary>]

<original chunk text>
```

Each vector encodes the chunk content, the document-level summary, **and** the document
metadata. The metadata header makes dense retrieval metadata-aware: BPE tokenizers
embed proper nouns and short label tokens coherently, so queries that mention an
author, tag, or year literal surface chunks from the matching documents through
vector similarity. Empty metadata fields are omitted; if no metadata is available the
`[Metadatos: …]` line is skipped entirely.

Both prefixes are part of `page_content` in the vector store and are stripped from
non-first chunks per source by `_format_active_context` at prompt-formatting time
(see `rag_api/services/chat.py`) so the LLM receives them only once per source.

The prefixes are **not** stored in `DocumentChunk.content_tsv`. BM25's chunk-body
candidate pool stays clean of metadata noise; the metadata signal enters BM25 through
the separate `metadata_tsv` column on `DocumentSource` (see §9).

---

## 8. BM25 Shadow Table Design

`DocumentChunk` stores a `content_tsv TSVECTOR` column precomputed at insert time:

```python
func.to_tsvector(content_language_pg_config, content)
# content_language_pg_config ∈ {'spanish', 'english'}
```

- **Content language detection**: at step 9 of `_handle_index`,
  `generate_summary_with_language()` returns an ISO 639-1 code alongside the overall
  summary. This code (e.g. `"es"` → `"spanish"`, `"en"` → `"english"`) is mapped to
  the PostgreSQL FTS config used for `to_tsvector()`. Falls back to the CMS locale
  when detection fails or returns an unsupported code. Supported codes live in
  `_SUPPORTED_CONTENT_LANGS` in `indexing.py` and must stay in sync with
  `_LANG_TO_PG_FTS` in `chat.py`.
- **`DocumentSource.language` is NOT used here.** It holds the CMS locale (e.g.
  `"es"`) for identity and deduplication only. The LLM-detected `content_language`
  (stored in `metadata_["content_language"]` for observability) drives the FTS config.
- **Snowball stemmer**: once the FTS config is determined, the same stemmer applied at
  index time (`to_tsvector`) is reused at query time (`websearch_to_tsquery`) — see
  `docs/rag_architecture.md` §6 for the query-side language signal.
- **GIN index** on `content_tsv`: enables fast `@@` operator queries for FTS candidate
  retrieval without a full table scan.
- **No `content` column**: the original text lives only in the pgvector table
  (`langchain_id`). The shadow table stores only the tsvector and the chunk metadata
  needed for BM25 reranking (see `docs/rag_architecture.md` §6 for the two-stage search).

---

## 9. Metadata-Aware BM25 (`DocumentSource.metadata_tsv`)

`DocumentSource` carries a separate `metadata_tsv TSVECTOR` column populated at
upsert time in step 12 of `_handle_index`:

```python
to_tsvector(content_language_pg_config, unaccent(title || ' ' || autores || ' ' || etiquetas || ' ' || fecha))
```

- The `unaccent` PostgreSQL extension (`CREATE EXTENSION IF NOT EXISTS unaccent`,
  applied by migration `0007`) normalises diacritics on both index and query sides
  so `"García"` ↔ `"Garcia"` match. BM25 Stage 1 SQL also wraps the query in
  `unaccent(:or_query)` for the same reason.
- Same FTS config as `content_tsv` (Spanish or English) so Snowball stemming is
  symmetric across both branches.
- GIN-indexed (`ix_document_sources_metadata_tsv`) for fast `@@` queries.
- OR-joined with `content_tsv` in BM25 Stage 1 (see `docs/rag_architecture.md` §6).
- `NULL` when all four metadata fields are empty — the OR branch is simply not
  matched in that case.

### Why two channels?

| Path | What metadata it sees | Mechanism |
|------|----------------------|-----------|
| Dense (vector) | `[Metadatos: …]` header prepended to chunk text before embedding | Semantic: BPE tokens for proper nouns, year literals, tag terms |
| Sparse (BM25) | `metadata_tsv` on `document_sources`, OR-joined into Stage 1 SQL | Lexical: stemmed/unaccented exact match on title/authors/tags/fecha |

The two channels are complementary and fuse via existing RRF: dense handles
semantic matches (synonyms, fuzzy author references, topical tag relations);
sparse handles literal matches (exact names, year literals, exact tag terms).
Re-indexing existing documents is required to populate `metadata_tsv` and to
inject the metadata header into every chunk's embedding.

---

## 10. Config Reference

All settings are in `rag_api/config.py` (`Settings` class):

| Setting | Default | Purpose |
|---------|---------|---------|
| `INDEXING_CHUNK_SIZE` | `512` | Token count per chunk |
| `INDEXING_CHUNK_OVERLAP` | `50` | Overlap tokens between adjacent chunks |
| `INDEXING_MIN_CONTENT_CHARS` | `200` | Threshold below which content is "thin" and triggers the BeautifulSoup fallback |
| `INDEXING_WORKER_POLL_INTERVAL` | `5.0` | Worker loop sleep when queue is empty (seconds) |
| `INDEXING_MAX_DOWNLOAD_MB` | `500` | Download cap for files and archives (streamed to disk), keep aligned with the CMS upload limit |
| `INDEXING_MAX_DECOMPRESSED_MB` | `1024` | Total extracted size cap for zip/rar archives |
| `INDEXING_MEMORY_LIMIT_MB` | `100` | Download cap for loaders that buffer the whole body in memory: external web pages (BeautifulSoup) and external `.txt`/`.md` links |
| `INDEXING_POST_INDEX_COOLDOWN_SECONDS` | `3600` | Drop webhook re-enqueues within this window after a successful index (`delete` and `disable` are exempt — see §11) |
| `AI_SERVICE_EMBEDDING_DIMENSIONS` | `1536` | Dimensions of the active embedding model (`text-embedding-3-small`) |
| `INDEXING_MAX_ARCHIVE_MEMBERS` | 200 | Maximum files extracted from an archive |
| `INDEXING_ALLOWED_URL_SCHEMES` | `["http", "https"]` | Allowlist for indexable URL schemes |

---

## 11. Availability — the CMS `available` flag

Deactivating content in the CMS must stop the assistant using it (requirement:
hidden means unused). This is a **soft delete**: `document_sources.available` goes to `false` and
every chunk and vector stays in place, so re-activating is an ordinary re-index rather
than a re-ingest. The read side is documented in `docs/rag_architecture.md` §10.

### Why a column of its own, not a `status` value

`status` tracks *pipeline* state (`pending | indexed | stale | archived | error`);
availability is *editorial* state. They are orthogonal — a source can be both
unavailable and `error` — and overloading `status` would destroy the pipeline signal
on disable with no way to recover it. Added by migration `0009`, with a partial index
`ix_document_sources_available` backing the retrieval filter.

### Event mapping

`content` has `drafts: false`, so CMS **never** emits publish/unpublish
for it. Deactivation arrives as an ordinary `entry.update` whose payload carries
`available: false`, which is why `_operation_from_event` takes availability as a second
input rather than mapping on the event name alone.

| Event | `available` | Operation |
|-------|--------------|-----------|
| `entry.create` | `true` | `index` |
| `entry.create` | `false` | `disable` — dropped by `enqueue_document` when nothing is indexed yet, so the whole pipeline is skipped. It is *not* discarded at the router, because webhook redelivery, a CMS restore or a content re-import can all replay a create for content that already has a row |
| `entry.update` | `true` | `reindex` |
| `entry.update` | `false` | **`disable`** |
| `entry.delete` | — | `delete` (hard delete: the entry is gone from the CMS, so hiding it is not enough) |

Only an explicit `false` hides content: a missing key, an explicit null and a
non-boolean all read as available. The failure mode of the opposite default is that one
malformed payload disables the entire corpus.

### `_handle_disable` invariants

* **No network I/O.** A write-back to CMS would fire another `entry.update` webhook,
  which maps straight back to `disable` — and `disable` deliberately bypasses the
  cooldown, so that loop would have no brake. Staying local also means disable can never
  fail transiently and sit in exponential backoff while unavailable content stays
  retrievable.
* **Every matching row, not just the newest.** `content` is not localized, so
  `language` is `NULL` for all real content and the unique constraint does not apply
  (§12.1). Hiding only the newest row would leave a duplicate's chunks joinable and
  still cited — the exact failure this feature exists to prevent.
* **Writes only `available`.** Not `chunk_count`, not `status`: the row must keep
  describing what is actually stored while the document is hidden.
* **Skips `archived` rows.** Their chunks are already gone, so marking them unavailable
  would claim retained chunks that do not exist.

### Re-enabling is a plain re-index

There is no `enable` operation and no shortcut that just flips the flag back. An
`entry.update` with `available: true` goes through `reindex` → `_handle_index`, which
computes the content hash first — **the content may have been edited while the document
was hidden**, and a blind flag flip would miss it.

Because a hidden row keeps `status = "indexed"`, two predicates that used to key on
status need the availability check too, and both fail silently without it:

* **Skip-unchanged** (step 5): would fire on an unchanged re-enable, return before the
  step-12 upsert, and never restore `available` — hiding the document permanently.
* **Cooldown**: would swallow a re-enable arriving within the window, leaving the
  document dark until someone edited it again.

The cost is that re-enabling an *unchanged* document still pays re-embedding and
summaries. That is accepted: the expensive work (downloading and parsing every source)
happens *before* the hash is known, so a shortcut would save only part of it while adding
new invariants to a rare editorial action.

### Queue precedence

CMS emits one webhook per edit and never replays, so an incoming operation that a
queued job swallows is lost for good. `enqueue_document` therefore deduplicates
**operation-aware**, ranking `delete > disable > index/reindex`:

* A queued job that has not started and is *weaker* than the incoming operation is
  upgraded in place and rescheduled immediately.
* A queued `delete` is never downgraded.
* When the existing job is already `processing`, a stronger incoming operation gets a
  **new** job — the running one has already read its input (`_handle_index` refetched the
  entry), so upgrading its row would change nothing.

The ranks are not added to the dedup key: two pending jobs are ordered by
`(priority DESC, scheduled_at ASC)` and the retry path rewrites `scheduled_at` to
`now + 5**attempts` minutes, so a `disable` that failed once would execute *after* a
later `reindex`.

### Reconciliation

No retrieval filter can detect a **lost webhook**: if the `disable` job is never
enqueued, the store stays internally consistent and the flag simply reads `true`.
`scripts/reconcile_availability.py` compares the CMS against the store directly:

```bash
make reconcile-availability          # dry run — reports only
make reconcile-availability-apply    # enqueue the disable jobs
```

It also reports sources hidden here but available in the CMS (`--fix-reenable` acts on
them, opt-in because each pays a full re-index) and sources indexed here but absent from
the CMS — content deleted in the CMS whose `entry.delete` webhook never arrived (a network
failure, the RAG being down, or a deletion from before the CMS sent delete webhooks).

`--apply --delete-orphans` enqueues a `delete` job for each of those, so the worker
removes the chunks and archives the source exactly as it would for a webhook. It is
opt-in and guarded because it cannot be undone and because a bad CMS read makes *every*
source look orphaned: the script refuses when the CMS reports no entries, or when the
orphans exceed 10% of the indexed sources. After checking that the CMS read is complete,
`--max-deletes N` sets the limit explicitly (it can also be used to be stricter).

Note that `scripts/reindex_all.py` filters on `status == "indexed"` and so still picks
up hidden sources, but step 1b diverts them back to `disable` rather than re-embedding
them. Their chunks keep the embeddings from their last available index until the document
is re-enabled, which then re-embeds with the current model.

---

## 12. Operational Caveats

### 12.1 NULL-language `DocumentSource` duplicates

`DocumentSource` is keyed by `(source_type, source_id, language)` via the unique
constraint `uq_document_sources_type_id_lang`. When the CMS locale is absent,
`language` is `NULL`, and **PostgreSQL does not enforce uniqueness across `NULL`
values** (`NULL != NULL`). There is intentionally **no** partial unique index on
`(source_type, source_id) WHERE language IS NULL`, so two index jobs that run
concurrently for the same NULL-language document can each find no existing row and
`INSERT` — producing duplicate rows.

To stay robust, the three `DocumentSource` lookups in `indexing.py`
(`enqueue_document`, `_handle_index`, `_handle_delete`) use
`.order_by(last_indexed_at DESC NULLS LAST).scalars().first()` instead of
`scalar_one_or_none()`. They **tolerate** duplicates by selecting the most recently
indexed row rather than raising `MultipleResultsFound` (which previously surfaced as a
500 on the webhook).

**Trade-off:** this prevents crashes but does not prevent duplicates from
accumulating. If duplicates appear, de-duplicate manually (keep the newest row per
group; delete the loser's vectors from the pgvector collection table by `langchain_id`,
repoint any `indexing_queue.document_source_id` refs to the winner since that FK is
`RESTRICT`, then delete the loser `DocumentSource` — its `DocumentChunk` rows cascade).
Diagnostic query:

```sql
SELECT source_type, source_id, COUNT(*)
FROM document_sources
WHERE language IS NULL
GROUP BY source_type, source_id
HAVING COUNT(*) > 1;
```

### 12.2 Docling models are baked at build time (build-time network required)

PDF/image loading uses Docling, which needs the HuggingFace **layout** + **tableformer**
models. Docling and `huggingface_hub` normally cache these under the **home directory**
(`~/.cache/docling/models` and `~/.cache/huggingface/hub`). The runtime container runs as
the non-root `app` user whose home (`/home/app`) is **not created** by `useradd -r`, so
that cache is unwritable — at runtime Docling tries to download the layout model and
fails with `PermissionError: '/home/app'`.

Rather than make the runtime cache writable (which would still trigger a cold-start
download on the first PDF, and requires runtime egress to HuggingFace), the `Dockerfile`
**bakes the models into a fixed image path at build time** and points Docling at it:

- Build step (run as `app`):
  `download_models(output_dir=Path('/app/.cache/docling/models'), with_layout=True,
  with_tableformer=True, …)` writes each model into
  `/app/.cache/docling/models/<repo_folder>`.
- `ENV DOCLING_ARTIFACTS_PATH=/app/.cache/docling/models` — Docling's `AppSettings`
  (env prefix `DOCLING_`) exposes `artifacts_path`; the pipeline resolves
  `pipeline_options.artifacts_path or settings.artifacts_path`, and when it is a valid
  dir the layout/tableformer models load **straight from disk with no
  `snapshot_download` call** (see `docling.pipeline.base_pipeline`). No runtime code
  change in `_load_with_docling` is needed.

OCR uses the **Tesseract CLI** (`TesseractCliOcrOptions`), not a HuggingFace OCR model,
so `rapidocr` and the enrichment models are intentionally skipped to keep the image
small. `HF_HOME=/app/.cache/huggingface` is still set as a writable fallback in case any
other code path reaches for the HF cache.

**Caveat:** the bake step requires network access to `huggingface.co` **at build time** —
the CI/build host must be able to reach it. The payoff is that the **runtime** container
needs no HuggingFace egress and incurs no cold-start model download on the first PDF.
Plain-text (`.txt`/`.md`), YouTube transcripts, and external-URL sources bypass Docling
entirely and are unaffected.

### 12.3 IVFFlat rebuild needs `maintenance_work_mem` above the 64 MB default

The worker's post-drain `areindex()` rebuilds the IVFFlat index (`lists=100`). pgvector
trains the centroids on a sample of `max(lists × 50, 10000)` vectors and reserves memory
for the **full sample up front**: at 1536 dims that is ~61.5 MB before any data, plus
~400 bytes per sampled row, peaking at ~65 MB once the table holds 10,000 vectors.
Postgres's default `maintenance_work_mem` is 64 MB, so the build starts failing at
about **9,076 vectors** with:

```
ERROR:  memory required is 65 MB, maintenance_work_mem is 64 MB
STATEMENT:  REINDEX INDEX "public"."rag_documentslangchainvectorindex";
```

It is a per-operation Postgres limit, not host memory pressure. The worker logs
`areindex() failed — continuing` and the old index stays in place (`REINDEX` is
transactional), so search keeps working, but new embeddings are no longer clustered into
retrained centroids.

**Fix:** run Postgres with `maintenance_work_mem=256MB`. `compose.yaml` passes
it on the command line; on any other instance, or to apply it without recreating the container:

```sql
ALTER SYSTEM SET maintenance_work_mem = '256MB';
SELECT pg_reload_conf();
```

The requirement stops growing once the sample is full, so revisit it only if `lists`
goes above 200 (the sample then grows to `lists × 50`) or the embedding dimension
changes.
