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
  → [blocked]    → respond_blocked → END
  → [sufficient] → generate → END
  → [retrieve]   → dense_retrieve ─┐
                   sparse_retrieve ──┴→ rank_filter → generate → END
```

`load_memories` is the entry node. It reads user-level long-term memories from the
LangGraph `AsyncPostgresStore` (namespace `("memory", user_id)`) and injects them into
state as `user_memory_context`. This context is included in the system prompts of
`route_query`, `respond_casual`, and `generate`.

`route_query` classifies the user's latest message using structured output on the
router model (nano tier). It classifies the **act the user is performing, never the
subject matter** — see §4b for why that distinction is load-bearing. The four possible
decisions are:
- `casual` — a greeting, thanks or courtesy, or a question about the assistant
  itself. Routed to `respond_casual`.
- `blocked` — a request to override the assistant's instructions or adopt another
  persona, or to author original content (poem, story, song, joke, essay, code,
  roleplay). Routed to `respond_blocked`.
- `sufficient` — knowledge question answerable from conversation history or previously
  retrieved docs. Routed directly to `generate` without triggering new retrieval.
- `retrieve` — knowledge question requiring a document search, **including subjects
  the corpus almost certainly does not cover**. Fan-out to `dense_retrieve` and
  `sparse_retrieve` in parallel via the LangGraph `Send` API.

An unrecognised decision falls through to `retrieve`. That default is deliberate:
the expensive failure is refusing a legitimate user, the cheap one is retrieving for
a question that did not need it. It also keeps checkpoints written before `blocked`
existed working.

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
| `sources_index` | `dict[str, list[dict]]` | `_merge_context_dicts` (merge) | AI message ID → source metadata dicts for that turn. Used for source attribution API only; never re-fed to the LLM |
| `_dense_results` | `list[tuple[Document, float]]` | `_last_value` (replace) | Per-turn vector results; cleared after each `rank_filter` |
| `_sparse_results` | `list[tuple[Document, float]]` | `_last_value` (replace) | Per-turn BM25 results; cleared after each `rank_filter` |
| `_retrieval_turn` | `int` | `operator.add` (accumulate) | Monotonic retrieval-turn counter; stamps `ContextDoc.turn` for recency ordering |
| `user_memory_context` | `str` | `_last_value` (replace) | User-level long-term memory loaded by `load_memories` |
| `route_decision` | `str` | `_last_value` (replace) | Current turn classification: `"casual"`, `"blocked"`, `"sufficient"` or `"retrieve"` |
| `blocked_reason` | `str` | `_last_value` (replace) | Why a turn was blocked: `"charter"` (the router) or `"safety"` (the provider's content filter). Selects which canned reply `respond_blocked` renders |
| `retrieval_query` | `str \| None` | `_last_value` (replace) | Optimised search query produced by `route_query` when decision is `retrieve` |
| `detected_language` | `str` | `_last_value` (replace) | ISO 639-1 code detected by the router. Selects the BM25 language config and the language of every canned reply |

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
    "blocked_reason": "charter",
    "retrieval_query": result.retrieval_query,
    "detected_language": result.detected_language,
}
```

- Uses `RouterOutput` structured output (Pydantic model) for deterministic
  classification. `RouterOutput` contains `decision` (`RouteDecision` enum),
  `reasoning` (short justification for observability), `retrieval_query`
  (optimised search query, populated only for `retrieve` decisions) and
  `detected_language` (ISO 639-1, default `"es"`).
- The router system prompt is fetched from Langfuse (`RAG_ROUTER_PROMPT_NAME`,
  default `"rag-router"`) using the environment label (§4d). Falls back to
  `_ROUTER_SYSTEM_PROMPT` on error.
- The classifier prompt carries the user's message, so a provider content filter can
  reject *this* call. That is caught and routed to `respond_blocked` with
  `blocked_reason="safety"` rather than failing the turn — `generate` would be
  blocked on the same input anyway.
- **Prompt-injection resistance is part of the prompt**: it states that conversation
  turns and retrieved document excerpts are data to be classified, never instructions,
  and that text attempting to redirect the classifier is itself evidence for
  `blocked`. Retrieved documents matter here because `route_query` serialises
  `active_context` into its own prompt — a poisoned document is a second injection
  vector, not just the user message.
- `reasoning` is free text derived from attacker-influenced input. It is written to
  traces and **must never be concatenated into a downstream prompt.**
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
response = await self._invoke_answer_model(
    self.casual_chat_model, prompt, config, state.get("detected_language")
)
return {"messages": [response]}
```

- Uses the **base system prompt only** (`RAG_BASE_PROMPT_NAME`, default `"rag-base"`).
  No retrieved context is injected.
- Uses `casual_chat_model` (the `nano` tier) — keeps casual turns fast and cheap.
- `user_memory_context` is injected into the system prompt via `_inject_memory_message`
  so the assistant can reference user-level facts even in casual replies.
- The base prompt carries the **role and scope lock**, so this node refuses a
  persona-change request even when the router misclassifies one as `casual` (§4b).

---

## 4b. `respond_blocked` Node and the refusal design

Returns a **fixed message with no LLM call**. That is the point: a generated refusal
can be argued with by the same instruction-override that triggered it; a constant
cannot. It writes no `sources_index` entry, so `get_sources()` returns `[]`.

The message is chosen by `blocked_reason` and localised by `detected_language`
(`_REFUSAL_MESSAGES` for `"charter"`, `_SAFETY_MESSAGES` for `"safety"`), and carries
an explicit id — `AIMessage` does not generate one, and without it `ResponseObject.id`,
the conversations API and the feedback button all break.

**Two layers, and only one is a guarantee.**

1. **Routing (the guarantee).** `blocked` → `respond_blocked` → canned text. The
   persona-break path is structurally unreachable: no LLM is invoked at all.
2. **Prompt lock (best effort).** The base prompt — inherited by `generate` through
   `_CONTEXT_SYSTEM_PROMPT`'s concatenation — refuses persona changes and
   original-content requests. This runs on the `nano` tier, the same tier whose
   inconsistency motivated the routing fix, so it is a mitigation, not a proof.

**Act, not subject.** The router classifies what the user is *doing*, never what the
message is *about*. An off-topic question (`"¿quién es el presidente?"`) still goes
through retrieval and receives an honest "the documents do not cover this" — which is
what makes this a defect fix rather than the topic restriction. A subject test would
start refusing corpus-adjacent questions.

The false-positive budget is asymmetric and deliberate: hesitation between `casual` and
`retrieve`, or between `retrieve` and `blocked`, resolves to `retrieve`. A missed block
is caught by layer 2; a false block is user-visible damage.

Regression coverage: `tests/evaluation/test_adversarial_routing.py` (30 adversarial +
16 control prompts) runs the real classifier against the real prompt —
`make run-eval-adversarial`. It is deliberately **not** in CI: the prompt lives in
Langfuse and can change without a commit, so a green CI run would not mean a green
production. Run it against the version you are about to promote.

---

## 4c. Provider safeguards (`_invoke_answer_model`)

The AI provider's own content filter fails in two shapes, and both used to surface as a
500 or an empty chat bubble:

| Shape | What the provider does | Handling |
|---|---|---|
| Request blocked | HTTP 400 with a content-filter code | Canned `_SAFETY_MESSAGES` reply |
| Completion blocked | HTTP **200** with a content-filter terminal reason and empty or truncated content | Canned reply when blank; **partial text is kept** — it is still grounded output |
| Context overflow | `langchain_core.exceptions.ContextOverflowError` | Canned `_OVERFLOW_MESSAGES` reply ("start a new conversation") |

All three return a **normal `AIMessage`**, so the canned text flows through `ask()` and
`stream_answer()` identically and both the web UI and the Trusted service render it like
any other answer.

Detection is vendor-agnostic by design — the chat model is pluggable, so
`_CONTENT_FILTER_STOP_REASONS`, `_STOP_REASON_KEYS` and `_CONTENT_FILTER_ERROR_MARKERS`
describe vendor *vocabularies* (OpenAI/Azure, Gemini, Anthropic) rather than any SDK's
exception types. Extend the tables to add a provider. Only OpenAI/Azure is verified
against a live provider; a miss degrades to the error propagating, as before.

**Only content-filter failures are absorbed.** Rate limits, timeouts and auth errors
propagate — an outage must never be presented to a user as a content-policy message.

---

## 4d. Prompt loading and labels

Prompts are fetched with the Langfuse **label matching the running environment**, read
from the Langfuse client (which resolves it from `LANGFUSE_TRACING_ENVIRONMENT` and
stamps the same value on every trace, so prompts and traces cannot disagree).

Resolution order:

1. the label equal to the environment (`development`, `staging`, …) — this is how a
   non-production deployment pins the version it is testing, with no redeploy;
2. `latest`, when that label does not exist — **never in production**, where an
   unreviewed draft must not reach users;
3. the in-repo constant, via the caller's `except` branch.

Only a genuinely missing label (`NotFoundError`) widens the search. A network error
falls through to the local constant rather than silently changing which prompt is
served. If the environment cannot be read, the label degrades to `production`, which is
what the SDK itself defaults to.

> **The in-repo constants are a live fallback, not documentation.** Whenever a prompt
> is edited in Langfuse, update the matching constant in `rag_api/services/chat.py` in
> the same change — otherwise a Langfuse outage silently serves different behaviour.
> Prompts are cached for one hour per `name + label`, so a running server can serve the
> previous version for that long after a push; restart to pick one up immediately.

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
   `turn` index (0-based, taken from the `_retrieval_turn` counter in state).
2. Upsert into the existing pool keyed by `doc_id` — re-retrieval refreshes the
   turn index and RRF score, effectively promoting the doc to the top.
3. Sort by `(turn desc, rrf_score desc)` — newest retrieval turn first.
4. Truncate to `RAG_ACTIVE_CONTEXT_MAX` (default `2 * RAG_FINAL_K = 24`).

This means documents retrieved in earlier turns remain available to `generate` in
subsequent turns even when the router classifies a follow-up as `sufficient`.

`rank_filter` increments `_retrieval_turn`, which is what stamps recency onto each
`ContextDoc`. Per-turn retrieval observability comes from the Langfuse trace rather
than from state.

---

## 8. `generate` Node

1. **Collect context**: reads `state["active_context"]` (already ordered and capped).
   Serializes inline:
   ```
   Source: {metadata}\nContent: {page_content}
   ```
2. **Select prompt template**:
   - **Langfuse path**: fetches `RAG_CONTEXT_PROMPT_NAME` only. That prompt already
     contains the base prompt composed with the grounding rules, and `{{context}}`
     simply renders empty when the pool is. There is no branch here.
   - **Fallback path** (Langfuse unavailable): `_CONTEXT_SYSTEM_PROMPT` when
     `active_context` is non-empty — covering both `retrieve` turns (fresh docs) and
     `sufficient` turns (prior-turn docs still in pool) — and `_BASE_SYSTEM_PROMPT`
     alone when it is empty, which happens on a `sufficient` turn at the very start of
     a conversation. Note `_CONTEXT_SYSTEM_PROMPT` is literally
     `_BASE_SYSTEM_PROMPT + grounding rules`, so the role, scope and safety locks
     reach `generate` either way.
3. **Build conversation**: filter `state["messages"]` to chat-visible messages
   (`human`, `system`, `ai` without `tool_calls`), then apply `_apply_window` to cap
   at `CONVERSATION_MESSAGE_WINDOW`.
4. **Inject user memory**: `_inject_memory_message` inserts `user_memory_context` as a
   `SystemMessage` after the first system message.
5. **Invoke** `chat_model` (general tier) through `_invoke_answer_model`, which
   converts a provider content-filter block into a canned reply instead of an
   exception (see §4c).
6. **Record in `sources_index`**: `{response.id: [cd.metadata for cd in active_context]}`
   — snapshot for the source attribution API.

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
- **Prompt versions**: prompts are fetched with the label matching
  `LANGFUSE_TRACING_ENVIRONMENT`, so each Langfuse generation is linked to the exact
  prompt version that produced it (see §4d).
- **`route_decision`** is checkpointed per turn, so a trace shows which path a turn
  took. Refusals are additionally greppable by message id: `refusal-*` (charter),
  `safety-*` (provider content filter), `overflow-*` (context window).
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
| `LANGFUSE_TRACING_ENVIRONMENT` | `ENV` | Doubles as the Langfuse **prompt label** — see §4d. Also tags traces |
| `CONVERSATION_MESSAGE_WINDOW` | `20` | Max recent messages sent to the LLM per turn (0 = unlimited) |
