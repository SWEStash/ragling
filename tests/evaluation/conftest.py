"""
Evaluation test fixtures.

The evaluation suite is STATELESS with respect to the database — it reads from
the stable "rag_eval" collection seeded by scripts/seed_eval_database.py.
No seeding or teardown happens here.

Prerequisites:
    make generate-samples         # once
    make seed-eval-db             # once (or when content changes)
    make generate-eval-data       # once (or when corpus changes) — single-turn
    make generate-multiturn-data  # once (or when corpus changes) — multi-turn
    make run-eval                 # runs single-turn + multi-turn together
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

_MANIFEST_PATH = (
    Path(__file__).parents[2] / "tests" / "fixtures" / "eval_db_manifest.json"
)
_SILVER_PATH = (
    Path(__file__).parents[2] / "tests" / "fixtures" / "eval_dataset_silver.json"
)
_MULTITURN_PATH = (
    Path(__file__).parents[2] / "tests" / "fixtures" / "eval_multiturn_dataset.json"
)


def _has_real_credentials() -> bool:
    from rag_api.config import Settings

    key = str(Settings().AI_SERVICE_API_KEY or "")
    return bool(key) and key != "test-key"


def _has_real_langfuse() -> bool:
    from rag_api.config import Settings

    s = Settings()
    pub = str(s.LANGFUSE_PUBLIC_KEY or "")
    sec = str(s.LANGFUSE_SECRET_KEY or "")
    return (
        bool(pub)
        and pub != "test-public-key"
        and bool(sec)
        and sec != "test-secret-key"
    )


def _eval_db_url() -> str:
    from rag_api.config import Settings

    return str(Settings().DATABASE_URI)


# ---------------------------------------------------------------------------
# Session-level prerequisites guard
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="session")
def _require_eval_prerequisites():
    """Skip all evaluation tests if prerequisites are not met."""
    if not _has_real_credentials():
        pytest.skip("Evaluation requires real AI credentials (AI_SERVICE_API_KEY)")

    if not _MANIFEST_PATH.exists():
        pytest.skip(
            "Eval DB not seeded. Run: make seed-eval-db\n"
            "  (requires real AI credentials and sample files: make generate-samples)"
        )

    manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))

    from rag_api.config import Settings

    settings = Settings()
    if manifest.get("embedding_model") != settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME:
        pytest.skip(
            f"Eval DB was seeded with embedding model '{manifest.get('embedding_model')}' "
            f"but current config uses '{settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME}'. "
            "Re-seed: make seed-eval-db-clean"
        )


# ---------------------------------------------------------------------------
# Settings and manifest
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def eval_manifest() -> dict:
    return json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def eval_settings():
    from rag_api.config import Settings

    return Settings()


# ---------------------------------------------------------------------------
# Database engines
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def eval_sync_engine():
    url = _eval_db_url()
    engine = create_engine(url)
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def eval_async_engine():
    url = _eval_db_url()
    engine = create_async_engine(url)
    yield engine


@pytest.fixture(scope="session")
def eval_pg_engine(eval_async_engine):
    return PGEngine.from_engine(eval_async_engine)


@pytest.fixture(scope="session")
def eval_db_session_factory(eval_async_engine):
    return async_sessionmaker(eval_async_engine, expire_on_commit=False)


# ---------------------------------------------------------------------------
# AI models
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def eval_embedding_model(eval_settings):
    return OpenAIEmbeddings(
        base_url=eval_settings.AI_SERVICE_ENDPOINT,
        model=eval_settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
        api_key=eval_settings.AI_SERVICE_API_KEY,
    )


@pytest.fixture(scope="session")
def eval_chat_model(eval_settings):
    # max_tokens explicit + streaming off: avoids LLMDidNotFinishException from
    # Ragas metrics (notably answer_relevancy) on Azure OpenAI deployments where
    # max_tokens=None defaults to a low cap and streaming truncates mid-response.
    return ChatOpenAI(
        base_url=eval_settings.AI_SERVICE_ENDPOINT,
        api_key=eval_settings.AI_SERVICE_API_KEY,
        model=eval_settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME,
        temperature=0,
        max_tokens=2048,
        timeout=60,
        max_retries=2,
        streaming=False,
    )


def aggregate_score(result, metric_name: str) -> float:
    """Extract a scalar mean score from a Ragas EvaluationResult.

    In current Ragas, ``result[metric_name]`` returns the per-row list, not a
    float — this helper returns the mean over non-null rows.
    """
    df = result.to_pandas()
    if metric_name not in df.columns:
        return 0.0
    series = df[metric_name].dropna()
    if series.empty:
        return 0.0
    return float(series.mean())


# ---------------------------------------------------------------------------
# Vector store — reads from the "rag_eval" collection, no seeding
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
async def eval_vector_store(eval_pg_engine, eval_embedding_model, eval_manifest):
    collection = eval_manifest.get("collection", "rag_eval")
    return await PGVectorStore.create(eval_pg_engine, eval_embedding_model, collection)


# ---------------------------------------------------------------------------
# RAGAssistant
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def eval_assistant(
    eval_vector_store,
    eval_chat_model,
    eval_db_session_factory,
    eval_settings,
    eval_langfuse_client,
):
    """
    RAGAssistant configured to mirror production (rag_api/dependencies.py::lifespan).

    Mirrors all params prod passes so eval measures the same system that ships:
    Langfuse-managed prompt, message window, assistant name, etc.

    Intentional omissions:
        - checkpointer: keep default MemorySaver. Eval threads are ephemeral
          per test; no PG checkpoint pollution.
        - store: leave None. Eval has no user identity, so load_memories
          short-circuits to empty user_memory_context — same as an
          unauthenticated invoke would do in prod.
    """
    from langfuse.langchain import CallbackHandler

    from rag_api.services.chat import RAGAssistant

    lf_client = eval_langfuse_client["client"] if eval_langfuse_client else None
    callback_handler = CallbackHandler() if eval_langfuse_client else None

    return RAGAssistant(
        vector_store=eval_vector_store,
        chat_model=eval_chat_model,
        db_session_factory=eval_db_session_factory,
        callback_handler=callback_handler,
        score_threshold=eval_settings.RAG_THRESHOLD_SCORE,
        assistant_name=eval_settings.RAG_ASSISTANT_NAME,
        retrieval_k=eval_settings.RAG_RETRIEVAL_K,
        bm25_min_score=eval_settings.RAG_BM25_MIN_SCORE,
        final_k=eval_settings.RAG_FINAL_K,
        langfuse_client=lf_client,
        generate_prompt_name=eval_settings.RAG_GENERATE_PROMPT_NAME,
        message_window=eval_settings.CONVERSATION_MESSAGE_WINDOW,
    )


# ---------------------------------------------------------------------------
# Evaluation dataset
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def eval_dataset() -> list[dict]:
    """Load the silver Q&A pairs from tests/fixtures/eval_dataset_silver.json."""
    if not _SILVER_PATH.exists():
        pytest.skip(
            "Silver dataset not found. Run: make generate-eval-data\n"
            "  (requires real AI credentials)"
        )
    data = json.loads(_SILVER_PATH.read_text(encoding="utf-8"))
    pairs = data.get("pairs", [])
    if not pairs:
        pytest.skip(
            "eval_dataset_silver.json is empty — re-run 'make generate-eval-data'"
        )
    return pairs


# ---------------------------------------------------------------------------
# Langfuse client (optional — for logging experiment runs)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def eval_langfuse_client(eval_settings):
    """Langfuse handle for the evaluation run.

    Returns a dict ``{"client", "trace_id", "run_name"}`` or ``None``.

    The trace id is minted via ``Langfuse.create_trace_id()`` (a pure helper)
    rather than ``start_as_current_span`` — the latter sets a current OTEL
    span at session-fixture scope, and subsequent per-question CallbackHandler
    invocations inherit it via contextvars, causing every eval question to
    nest under the same trace. ``create_score`` only needs a valid trace_id;
    no parent span is required.
    """
    if not _has_real_langfuse():
        return None
    try:
        from datetime import datetime, timezone

        from langfuse import Langfuse

        # environment="eval" isolates evaluation runs in the Langfuse UI from
        # dev / prod / e2e traffic. Built before eval_assistant constructs its
        # CallbackHandler, so the handler inherits this environment via
        # langfuse.get_client() (zero-arg lookup against the resource manager).
        client = Langfuse(
            public_key=eval_settings.LANGFUSE_PUBLIC_KEY,
            secret_key=eval_settings.LANGFUSE_SECRET_KEY,
            host=str(eval_settings.LANGFUSE_HOST),
            environment="eval",
        )
        run_name = f"eval-run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        trace_id = Langfuse.create_trace_id(seed=run_name)
        return {
            "client": client,
            "trace_id": trace_id,
            "session_id": run_name,
            "run_name": run_name,
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Multi-turn evaluation dataset
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def mt_dataset() -> list[dict]:
    """Load the multi-turn conversation dataset from tests/fixtures/eval_multiturn_dataset.json."""
    if not _MULTITURN_PATH.exists():
        pytest.skip(
            "Multi-turn dataset not found. Run: make generate-multiturn-data\n"
            "  (requires real AI credentials)"
        )
    data = json.loads(_MULTITURN_PATH.read_text(encoding="utf-8"))
    conversations = data.get("conversations", [])
    if not conversations:
        pytest.skip(
            "eval_multiturn_dataset.json is empty — re-run 'make generate-multiturn-data'"
        )
    return conversations


# ---------------------------------------------------------------------------
# Multi-turn helpers
# ---------------------------------------------------------------------------


async def replay_conversation(
    assistant, conversation: dict, langfuse_handle: dict | None = None
) -> dict:
    """Replay a multi-turn conversation through ChatSession (the prod code path).

    Driving the conversation through ChatSession (rather than calling
    RAGAssistant.invoke directly) ensures eval exercises the same composition
    as a real HTTP request and inherits its Langfuse callback wiring for free.

    When ``langfuse_handle`` is provided, the ChatSession is built with that
    handle's ``session_id`` so all per-turn traces group under one Langfuse
    Session in the UI.
    """
    from uuid import uuid4

    from rag_api.services.chat import ChatSession

    session_id = (
        langfuse_handle.get("session_id") if langfuse_handle is not None else None
    )
    chat_session = ChatSession(
        assistant=assistant,
        thread_id=str(uuid4()),
        langfuse_session_id=session_id,
    )

    turns_data = []
    for turn in conversation.get("turns", []):
        user_message = turn.get("user_message", "")
        if not user_message:
            continue

        try:
            last_message, _sources, _trace_id = await chat_session.ask(user_message)
        except Exception as exc:
            turns_data.append(
                {
                    "turn_number": turn.get("turn_number", 0),
                    "user_message": user_message,
                    "answer": "",
                    "contexts": [],
                    "error": str(exc),
                    "reference_answer": turn.get("reference_answer", ""),
                    "reference_topics": turn.get("reference_topics", []),
                    "expected_retrieval": turn.get("expected_retrieval", True),
                }
            )
            continue

        docs = await chat_session.get_contexts(message_id=last_message.id)
        contexts = [d.page_content for d in docs if d.page_content]

        turns_data.append(
            {
                "turn_number": turn.get("turn_number", 0),
                "user_message": user_message,
                "answer": str(last_message.content),
                "contexts": contexts,
                "error": None,
                "reference_answer": turn.get("reference_answer", ""),
                "reference_topics": turn.get("reference_topics", []),
                "expected_retrieval": turn.get("expected_retrieval", True),
            }
        )

    return {
        "conversation_id": conversation.get("conversation_id", ""),
        "pattern_type": conversation.get("pattern_type", ""),
        "reference_topics": conversation.get("reference_topics", []),
        "conversation_goal": conversation.get("conversation_goal", ""),
        "turns": turns_data,
    }


def build_ragas_multiturn_sample(replayed: dict):
    """Convert a replayed conversation into a Ragas MultiTurnSample.

    Maps the conversation turns to Ragas message types.
    """
    from ragas.dataset_schema import MultiTurnSample
    from ragas.messages import AIMessage as RagasAI
    from ragas.messages import HumanMessage as RagasHuman

    ragas_messages = []
    for turn in replayed.get("turns", []):
        if turn.get("error"):
            continue
        ragas_messages.append(RagasHuman(content=turn["user_message"]))
        ragas_messages.append(RagasAI(content=turn["answer"]))

    # Build reference from the last turn's reference_answer or conversation_goal
    reference = replayed.get("conversation_goal", "")
    turns = replayed.get("turns", [])
    if turns:
        last_ref = turns[-1].get("reference_answer", "")
        if last_ref:
            reference = last_ref

    return MultiTurnSample(
        user_input=ragas_messages,
        reference=reference,
        reference_topics=replayed.get("reference_topics", []),
    )
