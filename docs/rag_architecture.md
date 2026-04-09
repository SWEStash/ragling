# Developer Guide: RAG Query Architecture

## 1. Overview

RAG (Retrieval-Augmented Generation) augments LLM responses with relevant documents
fetched from the knowledge base. Rather than always retrieving, the LLM decides each
turn whether retrieval is necessary. When it is, **dense** (vector) and **sparse**
(BM25 keyword) retrieval run in parallel and their results are fused before generation.

The pipeline is implemented as a LangGraph state machine in
`rag_api/services/chat.py` (`RAGAssistant`). For the indexing pipeline that populates
the knowledge base, see `docs/indexing.md`.

---

## 2. LangGraph State Machine

### Graph topology

```
load_memories → query_or_respond
                  → [no tool_calls] → END
                  → [tool_calls]   → route_to_retrieval (fan-out via Send API)
                                         ├─ dense_retrieve
                                         └─ sparse_retrieve
                                         (fan-in) → rank_filter → generate → END
```

`load_memories` is the entry node. It reads user-level long-term memories from the
LangGraph `AsyncPostgresStore` (namespace `("memory", user_id)`) and injects them into
state as `user_memory_context`. This context is included in the system prompts of both
`query_or_respond` and `generate`, enabling personalized responses across conversations.

`route_to_retrieval` is a conditional edge function. When the LLM emits a `tool_calls`
list, it fires two `Send` objects — one for `dense_retrieve`, one for `sparse_retrieve`.
LangGraph executes both nodes in parallel and waits for both before advancing to
`rank_filter`. When no tool call is present, it routes directly to `END`.

### State schema (`RAGAssistant.State`)

| Field | Type | Reducer | Purpose |
|-------|------|---------|---------|
| `messages` | `list[BaseMessage]` | `add_messages` (append) | Full conversation history including tool messages |
| `context_index` | `Dict[str, List[Document]]` | `_merge_context_dicts` (merge dicts) | AI message ID → retrieved docs for that turn |
| `_dense_results` | `List[Tuple[Document, float]]` | `_last_value` (replace) | Per-turn vector results; reset after each `rank_filter` |
| `_sparse_results` | `List[Tuple[Document, float]]` | `_last_value` (replace) | Per-turn BM25 results; reset after each `rank_filter` |
| `retrieval_traces` | `List[RetrievalTrace]` | `_list_add` (accumulate) | Observability: per-turn scored results across the conversation |
| `user_memory_context` | `str` | `_last_value` (replace) | User-level long-term memory loaded by `load_memories` |

`_dense_results` and `_sparse_results` use `_last_value` (replace-on-write) so they
hold exactly one turn's data at a time. `retrieval_traces` and `context_index` accumulate
across all turns for observability and source attribution.

**Why LangGraph?** Native `Send` API for parallel fan-out, checkpointed state for
multi-turn conversations, streaming support, and clean node/edge separation without
manual orchestration code.

---

## 3. `query_or_respond` Node

```python
system_content = f"Your name is {self.assistant_name}, a joyful and helpful assistant."
memory_ctx = state.get("user_memory_context", "")
if memory_ctx:
    system_content += f"\n\nKnown information about this user:\n{memory_ctx}"

messages = _apply_window(_sanitize_messages(state["messages"]), self.message_window)
llm_with_tools = self.chat_model.bind_tools([retrieve])
response = await llm_with_tools.ainvoke([SystemMessage(system_content)] + messages)
```

- The `retrieve` tool is **schema-only** — its body is never executed. The LLM sees the
  tool signature and decides whether to call it.
- `_sanitize_messages` removes orphaned `AIMessage`s that carry `tool_calls` without a
  corresponding `ToolMessage`. This guards against interrupted graph runs that would
  otherwise cause OpenAI API errors on the next turn.
- `_apply_window` keeps only the last `CONVERSATION_MESSAGE_WINDOW` messages (default 20).
  This bounds token usage and prevents context rot in long conversations. The full history
  remains in checkpoints — only what is sent to the LLM is windowed.
- If `user_memory_context` is populated (by `load_memories`), it is appended to the
  system prompt so the LLM can reference user-level facts across conversations.
- If the LLM responds without calling `retrieve`, the graph routes to `END` — no
  retrieval, no context injection.

**Why let the LLM decide?** Hard-coded "always retrieve" wastes tokens and injects
irrelevant context for conversational turns (greetings, clarifications, follow-ups). The
LLM is a better gate than any keyword heuristic.

---

## 4. Dense Retrieval (`dense_retrieve` node)

```python
results = await self.vector_store.asimilarity_search_with_relevance_scores(
    query, k=self.retrieval_k, score_threshold=self.score_threshold
)
```

- **Algorithm**: pgvector cosine similarity on `text-embedding-3-small` vectors
  (1536 dimensions).
- **Hard filter**: results below `RAG_THRESHOLD_SCORE` (default 0.5) are dropped before
  the results enter `rank_filter`.
- **Candidate count**: `RAG_RETRIEVAL_K` (default 10) documents fetched from pgvector.

The indexed vectors include the contextual summary prefix (see `docs/indexing.md` §7),
so each vector encodes both chunk content and document-level context.

---

## 5. Sparse Retrieval — Two-Stage BM25 (`sparse_retrieve` node)

Full BM25 over the entire corpus would require loading all documents into memory.
Instead, a two-stage approximation keeps memory usage bounded:

### Stage 1 — PostgreSQL FTS candidate fetch

```sql
SELECT d.langchain_id, d.content, d.langchain_metadata
FROM {vector_store_table} d
JOIN document_chunks dc ON dc.id = d.langchain_id::text
WHERE dc.content_tsv @@ websearch_to_tsquery('spanish', :or_query)
LIMIT :candidates
```

- Query words are OR-joined: `"árboles modelo"` → `"árboles OR modelo"`. OR maximizes
  recall for the candidate set; precision is handled in Stage 2.
- `websearch_to_tsquery('spanish', …)` applies PostgreSQL's Spanish Snowball stemmer
  to query terms, matching the stemming applied to `content_tsv` at index time.
- Fetches `RAG_RETRIEVAL_K × bm25_candidate_multiplier` candidates (default 10 × 5 = 50)
  via the GIN index on `content_tsv`.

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
- Soft filter: results below `RAG_BM25_MIN_SCORE` (default 0.0, no filter) are dropped
  before `rank_filter`.

---

## 6. Rank Filter — Reciprocal Rank Fusion (`rank_filter` node)

RRF merges the two ranked lists without requiring score normalization:

```
score(doc) = Σ  1 / (rrf_k + rank + 1)
```

- `rrf_k = 60` (constant, hardcoded): dampens rank differences. Rank 1 → `1/61 ≈ 0.016`,
  rank 10 → `1/71 ≈ 0.014`. Small rank differences matter less than cross-list agreement.
- A document appearing in **both** dense and sparse lists has its scores **summed** —
  cross-list agreement amplifies its final score.
- Deduplication by `doc.id` (pgvector `langchain_id`).
- Result is capped at `RAG_FINAL_K` (default 5) documents passed to the generate node.

**Why RRF over score normalization?** Dense scores (cosine similarity, 0–1) and BM25
scores (unnormalized term-frequency weights) are on incompatible scales. RRF ignores raw
scores entirely and fuses rank lists — no normalization required, and it is robust to
score distribution shifts when the corpus or model changes.

After fusion, `rank_filter` emits a `ToolMessage` with the serialized context:

```
Source: {metadata}\nContent: {page_content}
```

It also writes a `RetrievalTrace` to the graph state with per-source scores for
observability (see §10).

---

## 7. `generate` Node

1. **Collect context**: gather `ToolMessage`s from the end of `state["messages"]` and
   concatenate their `content` (already serialized by `rank_filter`).
2. **Fetch system prompt** from Langfuse:
   ```python
   lf_prompt = langfuse_client.get_prompt(generate_prompt_name, cache_ttl_seconds=300)
   ```
   Falls back to the hardcoded `_GENERATE_SYSTEM_PROMPT` if Langfuse is unreachable or
   unconfigured. The `{{user_memory}}` variable is passed to Langfuse templates.
3. **Build conversation**: filter `state["messages"]` to chat-visible messages only
   (`human`, `system`, and `ai` without `tool_calls`), then apply `_apply_window` to cap
   at `CONVERSATION_MESSAGE_WINDOW`.
4. **Inject user memory**: if `user_memory_context` is set, append it to the fallback
   system prompt (for Langfuse templates, use the `{{user_memory}}` variable).
5. **Invoke** `chat_model` with the system prompt and conversation.

**Why Langfuse prompt versioning?** The generate system prompt can be updated in the
Langfuse UI without a code deploy. The `metadata={"langfuse_prompt": lf_prompt}`
attachment on the `ChatPromptTemplate` links each generation to a specific prompt version
in Langfuse traces, enabling A/B evaluation across prompt versions.

---

## 8. Conversation and Memory Management

Each user conversation maps to:
- A `Conversation` DB row (`rag_api/models/db.py`)
- A LangGraph `thread_id = str(conv.id)`

Graph state is checkpointed with `AsyncPostgresSaver` in production (keyed by `thread_id`),
or `MemorySaver` in tests.

`ChatSession` wraps a `thread_id`, `user_id`, and `RAGAssistant`, exposing:
- `ask(message)` — full response; returns `(AIMessage, sources, trace_id)`
- `stream_chunks(message)` — yields `(AIMessageChunk, metadata)` pairs for SSE

**Source attribution**: `context_index[ai_message.id]` → list of `Document` →
deduplicated `metadata["source_url"]` URLs. `get_sources_per_message()` returns the full
per-turn mapping for the entire conversation.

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

## 9. LLM Provider Abstraction

All LLM access goes through `rag_api/services/ai.py`, which uses LangChain's
`init_chat_model` for provider-agnostic model creation:

| Component | Description | Config |
|-----------|-------------|--------|
| `chat_model_general` | Full-capability model (RAG generation, tool calling) | `AI_SERVICE_CHAT_MODEL_PROVIDER`, `AI_SERVICE_CHAT_DEPLOYMENT_NAME` |
| `chat_model_mini` | Mid-tier model (reserved; falls back to general) | `AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME` |
| `chat_model_nano` | Cheapest tier — used by `generate_title` and `generate_summary` (falls back: nano → mini → general) | `AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME` |
| `get_ragas_eval_llm()` | Ragas-native LLM for eval metrics + dataset generation (falls back: eval → mini → general) | `AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME` |
| `embedding_model` | `OpenAIEmbeddings` | `AI_SERVICE_ENDPOINT`, `AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME` |

Switching chat providers requires only changing `AI_SERVICE_CHAT_MODEL_PROVIDER`
(e.g. `openai`, `anthropic`, `azure_openai`, `google_vertexai`) — no code changes in
`chat.py`, `indexing.py`, or routers. Current deployment: Azure OpenAI (GPT-4o-mini for
chat, `text-embedding-3-small` for embeddings, 1536 dimensions).

---

## 10. Observability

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

## 11. Config Reference

All settings are in `rag_api/config.py` (`Settings` class):

| Setting | Default | Purpose |
|---------|---------|---------|
| `RAG_THRESHOLD_SCORE` | `0.5` | Cosine similarity floor for dense results |
| `RAG_BM25_MIN_SCORE` | `0.0` | BM25 score floor for sparse results (0.0 = no filter) |
| `RAG_RETRIEVAL_K` | `10` | Candidates fetched from each retriever before RRF |
| `RAG_FINAL_K` | `5` | Documents passed to LLM after RRF fusion |
| `RAG_ASSISTANT_NAME` | `"Asistente"` | Name in the `query_or_respond` system prompt |
| `RAG_GENERATE_PROMPT_NAME` | `"rag-generate"` | Langfuse prompt name for the generate node |
| `CONVERSATION_MESSAGE_WINDOW` | `20` | Max recent messages sent to the LLM per turn (0 = unlimited) |
