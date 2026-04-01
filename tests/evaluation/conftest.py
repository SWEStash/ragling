"""
Evaluation test fixtures.

The evaluation suite is STATELESS with respect to the database — it reads from
the stable "rag_eval" collection seeded by scripts/seed_eval_database.py.
No seeding or teardown happens here.

Prerequisites:
    make generate-samples      # once
    make seed-eval-db          # once (or when content changes)
    make generate-eval-data    # once (or when corpus changes)
    make run-eval              # this suite
"""

from __future__ import annotations

import json
import os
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
    key = os.environ.get("AI_SERVICE_API_KEY", "")
    return bool(key) and key != "test-key"


def _has_real_langfuse() -> bool:
    pub = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    sec = os.environ.get("LANGFUSE_SECRET_KEY", "")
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
    return ChatOpenAI(
        base_url=eval_settings.AI_SERVICE_ENDPOINT,
        api_key=eval_settings.AI_SERVICE_API_KEY,
        model=eval_settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME,
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
        streaming=True,
    )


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
    eval_vector_store, eval_chat_model, eval_db_session_factory, eval_settings
):
    from rag_api.services.chat import RAGAssistant

    return RAGAssistant(
        vector_store=eval_vector_store,
        chat_model=eval_chat_model,
        db_session_factory=eval_db_session_factory,
        score_threshold=eval_settings.RAG_THRESHOLD_SCORE,
        final_k=eval_settings.RAG_FINAL_K,
        retrieval_k=eval_settings.RAG_RETRIEVAL_K,
        bm25_min_score=eval_settings.RAG_BM25_MIN_SCORE,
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
    """Real Langfuse client for logging evaluation experiment runs, or None."""
    if not _has_real_langfuse():
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=eval_settings.LANGFUSE_PUBLIC_KEY,
            secret_key=eval_settings.LANGFUSE_SECRET_KEY,
            host=str(eval_settings.LANGFUSE_HOST),
        )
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
    assistant, conversation: dict
) -> dict:
    """Replay a multi-turn conversation through the real RAGAssistant.

    Returns a dict with per-turn responses, contexts, and the full message history.
    """
    from uuid import uuid4

    from langchain_core.messages import AIMessage

    thread_id = str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    turns_data = []
    for turn in conversation.get("turns", []):
        user_message = turn.get("user_message", "")
        if not user_message:
            continue

        try:
            state = await assistant.invoke(user_message, config=config)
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

        messages = state.get("messages", [])
        ai_msgs = [m for m in messages if isinstance(m, AIMessage)]
        answer = ai_msgs[-1].content if ai_msgs else ""

        # Collect retrieved contexts for this turn
        context_index = state.get("context_index", {})
        contexts: list[str] = []
        if ai_msgs:
            last_id = ai_msgs[-1].id
            docs = context_index.get(last_id, [])
            for doc in docs:
                if doc.page_content:
                    contexts.append(doc.page_content)

        turns_data.append(
            {
                "turn_number": turn.get("turn_number", 0),
                "user_message": user_message,
                "answer": str(answer),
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
