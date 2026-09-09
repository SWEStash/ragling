# Developer Guide: RAG Query Architecture

## 1. Overview

RAG (Retrieval-Augmented Generation) augments LLM responses with relevant documents
fetched from the knowledge base. Rather than always retrieving, a lightweight router
classifies each turn and routes to the appropriate path — casual response, generation
from prior context, or full hybrid retrieval + generation. When retrieval runs,
**dense** (vector) and **sparse** (BM25 keyword) search run in parallel and their
results are fused before generation.

The pipeline is implemented as a LangGraph state machine in
`rag_api/services/chat.py` (`RAGAssistant`). For the indexing pipeline that populates
the knowledge base, see `docs/indexing.md`.

---

## 2. LangGraph State Machine

### Graph topology

```
load_memories → prune_context → route_query
  → [casual]     → respond_casual → END
  → [sufficient] → generate → END
  → [retrieve]   → dense_retrieve ─┐
                   sparse_retrieve ──┴→ rank_filter → generate → END
```

`load_memories` is the entry node. It reads user-level long-term memories from the
LangGraph `AsyncPostgresStore` (namespace `("memory", user_id)`) and injects them into
state as `user_memory_context`. This context is included in the system prompts of
`route_query`, `respond_casual`, and `generate`.

`route_query` classifies the user's latest message using structured output on the
router model (nano tier). The three possible decisions are:
- `casual` — greetings, thanks, small talk, off-topic. Routed to `respond_casual`.
- `sufficient` — knowledge question answerable from conversation history or previously
  retrieved docs. Routed directly to `generate` without triggering new retrieval.
- `retrieve` — knowledge question requiring a document search. Fan-out to
  `dense_retrieve` and `sparse_retrieve` in parallel via the LangGraph `Send` API.

Both retrieval nodes run in parallel and converge at `rank_filter`, which fuses their
results and updates the `active_context` pool. `generate` is always the terminal node
for the `sufficient` and `retrieve` paths.

`prune_context` runs before `route_query`, not after it, and is the single place the
checkpointed `active_context` is checked for availability (see §10). The pool has three
consumers — `route_query` serializes it into the router's prompt, `generate` answers
from it alone on the `sufficient` route without touching the database, and `rank_filter`
merges it with new results — so cleaning it once at the top of the turn covers all three
at one round trip. Placing it after the router instead would still hand a deactivated
document's text to the classifier on the turn after it was hidden.

### State schema (`RAGAssistant.State`)

| Field | Type | Reducer | Purpose |
|-------|------|---------|---------|
| `messages` | `list[BaseMessage]` | `add_messages` (append) | Full conversation history (human + AI messages only; no tool messages) |
| `active_context` | `list[ContextDoc]` | `_last_value` (replace) | Unified retrieved-docs pool. Deduped by `doc_id`, capped at `RAG_ACTIVE_CONTEXT_MAX`, ordered recency-first then RRF score. Written by `rank_filter`; consumed by `generate` |
| `context_index` | `dict[str, list[Document]]` | `_merge_context_dicts` (merge) | AI message ID → `active_context` snapshot at that turn. Used for source attribution API only |
| `_dense_results` | `list[tuple[Document, float]]` | `_last_value` (replace) | Per-turn vector results; cleared after each `rank_filter` |
| `_sparse_results` | `list[tuple[Document, float]]` | `_last_value` (replace) | Per-turn BM25 results; cleared after each `rank_filter` |
| `retrieval_traces` | `list[RetrievalTrace]` | `_list_add` (accumulate) | Observability: per-turn scored results across the conversation |
| `user_memory_context` | `str` | `_last_value` (replace) | User-level long-term memory loaded by `load_memories` |
| `route_decision` | `str` | `_last_value` (replace) | Current turn classification: `"casual"`, `"sufficient"`, or `"retrieve"` |
| `retrieval_query` | `str \| None` | `_last_value` (replace) | Optimised search query produced by `route_query` when decision is `retrieve` |

`active_context` is the key state field for cross-turn context continuity. It
accumulates retrieved documents across retrieval turns (deduped by `doc_id`) and
makes them available to `generate` even on subsequent `sufficient` turns where no
new retrieval occurs.

**Why LangGraph?** Native `Send` API for parallel fan-out, checkpointed state for
multi-turn conversations, streaming support, and clean node/edge separation without
manual orchestration code.

---

## 3. `route_query` Node

```python
router_llm = self.router_model.with_structured_output(RouterOutput)
result = await router_llm.ainvoke(prompt, config=config)
return {
    "route_decision": result.decision.value,
    "retrieval_query": result.retrieval_query,
}
```

- Uses `RouterOutput` structured output (Pydantic model) for deterministic
  classification. `RouterOutput` contains `decision` (`RouteDecision` enum),
  `reasoning` (short justification for observability), and `retrieval_query`
  (optimised search query, populated only for `retrieve` decisions).
- The router system prompt is fetched from Langfuse (`RAG_ROUTER_PROMPT_NAME`,
  default `"rag-router"`). Falls back to `_ROUTER_SYSTEM_PROMPT` on error.
- The `nano` model tier is used for routing — faster and cheaper than the general
  model, suitable for classification tasks.
- `_apply_window` and `_sanitize_messages` are applied to the conversation before
  routing, matching the same pre-processing used in generation.

**Why a classifier over let-the-LLM-decide?** Structured output gives deterministic
routing with a small model. Casual queries skip retrieval entirely; follow-ups
classified as `sufficient` reuse previously retrieved context without a round-trip
to the DB.

---

## 4. `respond_casual` Node

```python
response = await self.router_model.ainvoke(prompt, config=config)
return {"messages": [response]}
```

- Uses the **base system prompt only** (`RAG_BASE_PROMPT_NAME`, default `"rag-base"`).
  No retrieved context is injected.
- Also uses the `nano`/router model — keeps casual turns fast and cheap.
- `user_memory_context` is injected into the system prompt via `_inject_memory_message`
  so the assistant can reference user-level facts even in casual replies.

---

## 5. Dense Retrieval (`dense_retrieve` node)

```python
results = await self.vector_store.asimilarity_search_with_relevance_scores(
    query,
    k=self.retrieval_k * self.dense_overfetch,
    score_threshold=self.score_threshold,
)
# then: drop chunks whose document is unavailable, preserving order, and trim
# back to retrieval_k
```

- **Algorithm**: pgvector cosine similarity on `text-embedding-3-small` vectors
  (1536 dimensions).
- **Hard filter**: results below `RAG_THRESHOLD_SCORE` (default 0.5) are dropped
  before entering `rank_filter`.
- **Candidate count**: `RAG_RETRIEVAL_K × RAG_DENSE_OVERFETCH` (default 15 × 3 = 45)
  documents fetched from pgvector, trimmed back to `RAG_RETRIEVAL_K` after filtering.
- **Availability filter**: unlike the sparse path, the vector search cannot join
  `document_sources`, so content deactivated in the CMS is removed afterwards by a
  single indexed lookup (see §10). The over-fetch is what keeps the surviving pool at
  `RAG_RETRIEVAL_K` when hidden documents rank well; filtering `k` rows directly would
  quietly return fewer. Filtering preserves rank order, because RRF fuses on rank
  position — reordering here would corrupt the fusion. Returning fewer than
  `RAG_RETRIEVAL_K` is correct once the available pool is exhausted.
- The query used is `state["retrieval_query"]` — the optimised search query produced
  by `route_query`, not the raw user message.

The indexed vectors include the contextual summary prefix (see `docs/indexing.md` §7),
so each vector encodes both chunk content and document-level context.

---

## 6. Sparse Retrieval — Two-Stage BM25 (`sparse_retrieve` node)

Full BM25 over the entire corpus would require loading all documents into memory.
Instead, a two-stage approximation keeps memory usage bounded:

### Stage 1 — PostgreSQL FTS candidate fetch

```sql
SELECT d.langchain_id, d.content, d.langchain_metadata
FROM {vector_store_table} d
JOIN document_chunks dc ON dc.id = d.langchain_id::text
JOIN document_sources ds ON ds.id = dc.document_source_id
WHERE
    ds.available
    AND (
        dc.content_tsv @@ websearch_to_tsquery(:pg_fts_config, unaccent(:or_query))
        OR ds.metadata_tsv @@ websearch_to_tsquery(:pg_fts_config, unaccent(:or_query))
    )
-- :pg_fts_config is 'spanish' or 'english', derived from detected_language
LIMIT :candidates
```

- Query words are OR-joined: `"árboles modelo"` → `"árboles OR modelo"`. OR maximizes
  recall for the candidate set; precision is handled in Stage 2.
- `:pg_fts_config` is derived from `detected_language` (the ISO 639-1 code the router
  LLM infers from the user's message) via `_LANG_TO_PG_FTS` (e.g. `"es"` → `"spanish"`).
  Both sides apply the same Snowball stemmer — index time via `to_tsvector`, query time
  via `websearch_to_tsquery` — so stemmed token forms match on both sides.
- `unaccent()` wraps the query (and the indexed `metadata_tsv`) so author names with
  diacritics — `"García"` ↔ `"Garcia"` — match across accent variants.
- **Metadata branch (`ds.metadata_tsv`)** — a per-document tsvector built at index
  time from `titulo`, `autores`, `etiquetas`, and `fecha` (see `docs/indexing.md` §9).
  OR-joining it into Stage 1 expands the candidate pool to include chunks whose
  document metadata matches even when the chunk body does not contain the query
  terms (e.g. `"papers by García"`, `"ensemble_methods"`, `"2023"`). Backed by a GIN
  index on `document_sources.metadata_tsv`.
- **Cross-language note**: BM25 is lexical — querying in language A for content indexed
  in language B produces no candidates. Dense retrieval handles cross-language retrieval;
  BM25 supplements within the same language only.
- Fetches `RAG_RETRIEVAL_K × bm25_candidate_multiplier` candidates (default 15 × 5 = 75)
  via the GIN indexes on `content_tsv` and `metadata_tsv`.
- **`ds.available`** excludes content deactivated in the CMS (see §10). The two match
  branches **must stay parenthesized**: `AND` binds tighter than `OR`, so appending the
  predicate instead would yield `content OR (metadata AND available)` — filtering only
  the metadata branch while hidden content still returns through a plain content match.
  Unlike the dense path this needs no over-fetch, because `LIMIT` is applied after the
  filter.

**Two language signals, different roles**: `content_language` (LLM-detected at index
time via `generate_summary_with_language()`, stored in `metadata_["content_language"]`)
determines which FTS stemmer is baked into each document chunk's `content_tsv`.
`detected_language` (LLM-classified at query time from the user's message) determines
which stemmer to apply to the search query. When both match, BM25 finds the correct
stemmed tokens on both sides. See `docs/indexing.md` §8 for the index-side details.

### Stage 2 — Python BM25 reranking

```python
tokenized_corpus = [_tokenize_spanish(row.page_content) for row in rows]
bm25 = BM25Okapi(tokenized_corpus)
scores = bm25.get_scores(_tokenize_spanish(query))
```

- `_tokenize_spanish` applies the same Snowball Spanish stemmer as PostgreSQL, ensuring
  token forms are consistent between corpus and query. Without this, a document retrieved
  by FTS via a stemmed match (e.g. query "cortar" → FTS finds "cortando") would receive
  a BM25 score of 0 because "cortar" ≠ "cortando" as raw tokens.
- `BM25Okapi` from `rank_bm25` computes IDF over the **candidate set**, not the full
  corpus. This is an approximation acceptable at current scale (hundreds–low thousands
  of chunks). For corpus-wide BM25, a dedicated search engine would be required.
- Soft filter: results below `RAG_BM25_MIN_SCORE` (default 0.1; 0.0 = no filter) are dropped
  before `rank_filter`.

---

## 7. Rank Filter — RRF + Active Context Pool (`rank_filter` node)

### Reciprocal Rank Fusion

RRF merges the two ranked lists without requiring score normalization:

```
score(doc) = Σ  1 / (rrf_k + rank + 1)
```

- `rrf_k = 60` (constant, hardcoded): dampens rank differences. Rank 1 → `1/61 ≈ 0.016`,
  rank 10 → `1/71 ≈ 0.014`. Small rank differences matter less than cross-list agreement.
- A document appearing in **both** dense and sparse lists has its scores **summed** —
  cross-list agreement amplifies its final score.
- Deduplication by `doc.id` (pgvector `langchain_id`).
- Result is capped at `RAG_FINAL_K` (default 12) documents per retrieval turn.

**Why RRF over score normalization?** Dense scores (cosine similarity, 0–1) and BM25
scores (unnormalized term-frequency weights) are on incompatible scales. RRF ignores raw
scores entirely and fuses rank lists — no normalization required, and it is robust to
score distribution shifts when the corpus or model changes.

### Active context pool update

After fusion, `rank_filter` updates the `active_context` pool:

1. Build `ContextDoc` entries for each fused result, tagging each with the current
   `turn` index (0-based, equal to `len(retrieval_traces)` before appending this turn).
2. Upsert into the existing pool keyed by `doc_id` — re-retrieval refreshes the
   turn index and RRF score, effectively promoting the doc to the top.
3. Sort by `(turn desc, rrf_score desc)` — newest retrieval turn first.
4. Truncate to `RAG_ACTIVE_CONTEXT_MAX` (default `2 * RAG_FINAL_K = 24`).

This means documents retrieved in earlier turns remain available to `generate` in
subsequent turns even when the router classifies a follow-up as `sufficient`.

`rank_filter` also writes a `RetrievalTrace` to `retrieval_traces` (with per-source
dense/sparse/fused scores) for observability.

---

## 8. `generate` Node

1. **Collect context**: reads `state["active_context"]` (already ordered and capped).
   Serializes inline:
   ```
   Source: {metadata}\nContent: {page_content}
   ```
2. **Select prompt template**:
   - If `active_context` is **non-empty** (regardless of `route_decision`): fetch base
     prompt + context-extension prompt from Langfuse (`RAG_BASE_PROMPT_NAME` +
     `RAG_CONTEXT_PROMPT_NAME`). Falls back to `_BASE_SYSTEM_PROMPT` +
     `_CONTEXT_SYSTEM_PROMPT` on error. This covers both `retrieve` turns (fresh docs)
     and `sufficient` turns (prior-turn docs still in pool).
   - If `active_context` is **empty**: base prompt only. This occurs on a `sufficient`
     turn at the very start of a conversation before any retrieval has happened.
3. **Build conversation**: filter `state["messages"]` to chat-visible messages
   (`human`, `system`, `ai` without `tool_calls`), then apply `_apply_window` to cap
   at `CONVERSATION_MESSAGE_WINDOW`.
4. **Inject user memory**: `_inject_memory_message` inserts `user_memory_context` as a
   `SystemMessage` after the first system message.
5. **Invoke** `chat_model` (general tier) with the composed prompt.
6. **Record in context_index**: `{response.id: [Document(...) for cd in active_context]}`
   — snapshot for source attribution API.

**Why active_context instead of ToolMessages?** The current design has no ToolMessages
in the message list. Retrieval results live in structured state keys, which is cleaner
(no message-list pollution), allows cross-turn reuse without re-retrieving, and enables
a bounded pool size.

---

## 9. Conversation and Memory Management

Each user conversation maps to:
- A `Conversation` DB row (`rag_api/models/db.py`)
- A LangGraph `thread_id = str(conv.id)`

Graph state is checkpointed with `AsyncPostgresSaver` in production (keyed by `thread_id`),
or `MemorySaver` in tests.

`ChatSession` wraps a `thread_id`, `user_id`, and `RAGAssistant`, exposing:
- `ask(message)` — full response; returns `(AIMessage, sources, trace_id)`
- `stream_chunks(message)` — yields `(AIMessageChunk, metadata)` pairs for SSE

**Source attribution**: `sources_index[ai_message.id]` → list of metadata dicts →
deduplicated URLs extracted via `_get_public_url()`, which prefers `metadata["cms_public_url"]`
(the public CMS frontend URL, e.g. `https://example.org/contents/<source_id>`)
over `metadata["source_url"]` (the raw source URL). `cms_public_url` is injected at indexing
time from the `PUBLIC_CONTENT_BASE_URL` setting. When not set, `source_url` is used as
fallback. Because `sources_index` stores the full `active_context` snapshot (not just new docs),
sources from earlier turns propagate forward and remain visible in the API response for
follow-up answers.

### Long-term memory

User-level memories persist across conversations via `AsyncPostgresStore`, a key-value
store with hierarchical namespaces backed by PostgreSQL. Memories are stored under the
namespace `("memory", user_id)` with a user-defined key (e.g. `"name"`, `"field"`).

The `load_memories` graph node reads all memories for the current user at the start of
each turn and injects them into the system prompt. Memory CRUD is exposed via API
endpoints (`GET/PUT/DELETE /api/v1/chat/memory/`).

### Message windowing

To prevent unbounded token growth in long conversations, only the last
`CONVERSATION_MESSAGE_WINDOW` messages (default 20) are sent to the LLM. The full
message history remains in checkpoints for state replay and source attribution.

### Conversation archival

Archived conversations (`is_archived = True`) are excluded from the default conversation
listing. Archival is currently manual via the `PATCH` endpoint.

---

## 10. Availability Filtering (CMS `available`)

Deactivating content in the CMS (`content.available = false`) sets
`document_sources.available = false` and **keeps every chunk and vector in place**, so
re-activating it is an ordinary re-index rather than a re-ingest. See
`docs/indexing.md` §11 for the write side.

Because nothing is deleted, the read side is what enforces the guarantee — the requirement
is that hidden documents are neither found nor used by the assistant. Four surfaces filter, and all four are needed:

| Surface | Mechanism | Why it alone is not enough |
|---------|-----------|----------------------------|
| `sparse_retrieve` (§6) | `ds.available` in the Stage 1 SQL | Dense results never pass through it |
| `dense_retrieve` (§5) | post-filter + over-fetch | Only covers freshly retrieved chunks |
| `prune_context` (§2) | prune the checkpointed `active_context`, once per turn before the router | The pool outlives retrieval, feeds the router's prompt, and the `sufficient` route never queries the database |
| `get_sources` | filter on read | `sources_index` is checkpointed per AI message and never rewritten, so old answers keep resolving their links |

All four share one helper keyed on **`(source_type, documentId)`** rather than the chunk
id. That is the only key available everywhere: the metadata dicts replayed by
`get_sources` carry no chunk id, while every chunk written by the indexer carries both.

The helper **fails open** — on a database error it keeps the retrieved documents rather
than returning an empty context. Blanking the assistant's whole context is a worse
outcome than briefly showing content that was just hidden, and the indexing path is what
guarantees the flag gets set; this is the read-side backstop.

**What this cannot cover:** a lost indexing webhook. If the `disable` job is never
enqueued, the store stays internally consistent and the flag simply reads `true`, so no
filter can detect it. `scripts/reconcile_availability.py` (`make reconcile-availability`)
compares the CMS against the store directly and closes that gap.

`routers/contents.py` is deliberately **not** filtered: those M2M endpoints exist so the
CMS can inspect what is indexed, and hiding rows there would make "why isn't my document
showing up?" undiagnosable. They are not part of the assistant surface.

---

## 11. LLM Provider Abstraction

All LLM access goes through `rag_api/services/ai.py`, which uses LangChain's
`init_chat_model` for provider-agnostic model creation:

| Component | Description | Config |
|-----------|-------------|--------|
| `chat_model_general` | Full-capability model (RAG generation) | `AI_SERVICE_CHAT_MODEL_PROVIDER`, `AI_SERVICE_CHAT_DEPLOYMENT_NAME` |
| `chat_model_mini` | Mid-tier model (reserved; falls back to general) | `AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME` |
| `chat_model_nano` | Cheapest tier — used by `route_query`, `respond_casual`, `generate_title`, `generate_summary`, `generate_summary_with_language` (falls back: nano → mini → general) | `AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME` |
| `get_ragas_eval_llm()` | Ragas-native LLM for eval metrics + dataset generation (falls back: eval → mini → general) | `AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME` |
| `embedding_model` | `OpenAIEmbeddings` | `AI_SERVICE_ENDPOINT`, `AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME` |

Switching chat providers requires only changing `AI_SERVICE_CHAT_MODEL_PROVIDER`
(e.g. `openai`, `anthropic`, `azure_openai`, `google_vertexai`) — no code changes in
`chat.py`, `indexing.py`, or routers. Current deployment: Azure OpenAI (GPT-4o-mini for
chat, `text-embedding-3-small` for embeddings, 1536 dimensions).

---

## 12. Observability

- **Langfuse tracing**: a `LangfuseCallbackHandler` is attached to each graph invocation
  via `config["callbacks"]`. Traces from all turns of a conversation are grouped under
  the same `session_id = thread_id`.
- **`RetrievalTrace`**: accumulated in graph state across all conversation turns. Each
  trace contains the query string and `dense_results`, `sparse_results`, and
  `fused_results` with individual scores — useful for diagnosing retrieval quality.
- **User feedback**: `POST /v1/feedback/` → `post_observability_score()` background task
  → `LangfuseBackend.post_score()` → stored in `Feedback.ext_score_id`. See
  `docs/observability_backend.md` for extending this with other backends.

---

## 13. Config Reference

All settings are in `rag_api/config.py` (`Settings` class):

| Setting | Default | Purpose |
|---------|---------|---------|
| `RAG_THRESHOLD_SCORE` | `0.5` | Cosine similarity floor for dense results |
| `RAG_BM25_MIN_SCORE` | `0.1` | BM25 score floor for sparse results (0.1 default; 0.0 = no filter) |
| `RAG_RETRIEVAL_K` | `15` | Candidates fetched from each retriever before RRF |
| `RAG_DENSE_OVERFETCH` | `3` | Multiplier applied to `RAG_RETRIEVAL_K` by the dense retriever, so its availability filter cannot shrink the pool (see §5, §10) |
| `RAG_FINAL_K` | `12` | Documents kept per retrieval turn after RRF fusion |
| `RAG_ACTIVE_CONTEXT_MAX` | `2 × RAG_FINAL_K` | Max docs in the `active_context` pool across turns (LRU by turn, then RRF score) |
| `RAG_ASSISTANT_NAME` | `"Asistente"` | Assistant name in the base system prompt |
| `RAG_ROUTER_PROMPT_NAME` | `"rag-router"` | Langfuse prompt name for the `route_query` node |
| `RAG_BASE_PROMPT_NAME` | `"rag-base"` | Langfuse prompt name for the shared base system prompt (persona, tone, guardrails) |
| `RAG_CONTEXT_PROMPT_NAME` | `"rag-generate"` | Langfuse prompt name for the context-extension grounding instructions |
| `CONVERSATION_MESSAGE_WINDOW` | `20` | Max recent messages sent to the LLM per turn (0 = unlimited) |
