"""
Evaluation test fixtures.

The evaluation suite is STATELESS with respect to the database — it reads from
the stable "rag_eval" collection seeded by scripts/seed_database.py.
No seeding or teardown happens here.

Prerequisites:
    make generate-samples         # once
    make seed-eval-db             # once (or when content changes)
    make generate-eval-data       # once (or when corpus changes) — single-turn
    make generate-multiturn-data  # once (or when corpus changes) — multi-turn
    make run-eval                 # runs single-turn + multi-turn together, see Makefile for details
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

import pytest
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SanitizingChatModel — strips bare control chars from LLM responses
# ---------------------------------------------------------------------------

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class SanitizingChatModel(BaseChatModel):
    """Wraps any BaseChatModel and strips bare control characters from responses.

    Azure OpenAI sometimes embeds literal control characters (carriage returns,
    form-feeds, etc.) in JSON-formatted completions when the content is long or
    contains non-ASCII text. Pydantic's model_validate_json rejects these with
    a json_invalid error. This wrapper strips them before the response reaches
    Ragas's parsing layer, without touching the provider-specific implementation.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    inner: BaseChatModel

    @property
    def _llm_type(self) -> str:
        return f"sanitizing_{self.inner._llm_type}"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._clean(
            self.inner._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        )

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._clean(
            await self.inner._agenerate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
        )

    @staticmethod
    def _clean(result: ChatResult) -> ChatResult:
        cleaned = []
        for gen in result.generations:
            if isinstance(gen, ChatGeneration) and isinstance(gen.message, AIMessage):
                content = gen.message.content
                if isinstance(content, str):
                    content = _CONTROL_RE.sub("", content)
                cleaned.append(
                    ChatGeneration(
                        message=AIMessage(
                            content=content,
                            id=gen.message.id,
                            additional_kwargs=gen.message.additional_kwargs,
                        ),
                        generation_info=gen.generation_info,
                    )
                )
            else:
                cleaned.append(gen)
        return ChatResult(generations=cleaned, llm_output=result.llm_output)


_FIXTURES_DIR = Path(__file__).parents[2] / "tests" / "fixtures"
_MANIFEST_PATH = _FIXTURES_DIR / os.getenv(
    "EVAL_MANIFEST_FILE", "eval_db_manifest.json"
)
_SILVER_PATH = _FIXTURES_DIR / os.getenv(
    "EVAL_DATASET_FILE", "eval_dataset_silver.json"
)
_MULTITURN_PATH = _FIXTURES_DIR / os.getenv(
    "EVAL_MT_DATASET_FILE", "eval_multiturn_dataset.json"
)
# Requests to the provider at the same time. Lower it if you hit rate limits.
EVAL_CONCURRENCY = int(os.getenv("EVAL_CONCURRENCY", "6"))

_EVAL_CACHE_DIR = Path(__file__).parents[2] / "tests" / "fixtures" / "eval_cache"
_MT_CACHE_FILE = _EVAL_CACHE_DIR / os.getenv("EVAL_MT_CACHE_FILE", "mt_responses.json")
_ST_CACHE_FILE = _EVAL_CACHE_DIR / os.getenv(
    "EVAL_CACHE_FILE", "single_turn_responses.json"
)


# ---------------------------------------------------------------------------
# Response cache — skip expensive RAG inference on re-runs
# ---------------------------------------------------------------------------


def _eval_cache_enabled() -> bool:
    """True when EVAL_USE_CACHE=1 is set in the environment."""
    return os.getenv("EVAL_USE_CACHE", "").strip() not in ("", "0")


def load_response_cache(cache_file: Path) -> dict | None:
    """Load cached inference results from *cache_file*.

    Returns the parsed dict on a cache hit, or ``None`` when:
    - ``EVAL_USE_CACHE`` is not set (cache disabled)
    - The file does not exist (first run)
    - The file is unreadable / malformed

    Callers treat ``None`` as a miss and fall through to live inference.
    """
    if not _eval_cache_enabled():
        return None
    if not cache_file.exists():
        logger.info(
            "Response cache MISS: %s — will run inference and save result",
            cache_file.name,
        )
        return None
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        logger.info(
            "Response cache HIT: %s (cached_at=%s)",
            cache_file.name,
            data.get("cached_at", "?"),
        )
        return data
    except Exception as exc:
        logger.warning(
            "Failed to load response cache %s: %s — running fresh inference",
            cache_file,
            exc,
        )
        return None


def save_response_cache(cache_file: Path, data: dict) -> None:
    """Persist *data* to *cache_file*.

    No-op when ``EVAL_USE_CACHE`` is not set — keeps the cache directory
    clean on normal (non-cached) runs. The saved payload includes a
    ``cached_at`` ISO timestamp for auditing.
    """
    if not _eval_cache_enabled():
        return
    _EVAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        payload = {
            "cached_at": datetime.now(timezone.utc).isoformat(),
            **data,
        }
        cache_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("Response cache saved → %s", cache_file.name)
    except Exception as exc:
        logger.warning("Failed to save response cache %s: %s", cache_file, exc)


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


@pytest.fixture(scope="session")
def eval_run_name():
    """Generate a timestamped run name for this evaluation session."""
    return f"eval-run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------


class EvalCSVExporter:
    """Accumulates eval metrics across the session and writes CSVs at teardown.

    All ``record_*`` methods are no-ops if the corresponding data structures
    are empty, so callers never need to guard against empty state.
    """

    def __init__(self, output_dir: Path, run_name: str) -> None:
        self._output_dir = output_dir
        self._run_name = run_name
        # Single-turn: base Q&A rows + per-metric value lists (same order)
        self._st_base: list[dict] = []
        self._st_metrics: dict[str, list] = {}
        # Multi-turn: accumulated per-conversation and per-turn rows (dict for idempotent upsert)
        self._mt_conv_rows: dict[str, dict] = {}  # keyed by conversation_id
        self._mt_turn_rows: dict[
            tuple, dict
        ] = {}  # keyed by (conversation_id, turn_number)
        # Aggregated summary rows
        self._summary_rows: list[dict] = []
        # Eval run metadata (dataset sizes, totals)
        self._metadata: dict[str, int | str] = {}

    def record_single_turn_base(
        self,
        questions: list[str],
        ground_truths: list[str],
        answers: list[str],
        trace_ids: list[str | None],
        question_types: list[str],
    ) -> None:
        """Store base Q&A rows once; subsequent calls are ignored."""
        if self._st_base:
            return
        self._st_base = [
            {
                "question": q,
                "ground_truth": gt,
                "answer": a,
                "trace_id": tid or "",
                "question_type": qt,
            }
            for q, gt, a, tid, qt in zip(
                questions, ground_truths, answers, trace_ids, question_types
            )
        ]

    def record_single_turn_metric(self, metric_name: str, values: list) -> None:
        """Store one column of per-question scores (same order as base rows)."""
        self._st_metrics[metric_name] = values

    def record_multiturn_conv_score(
        self,
        conv_id: str,
        pattern_type: str,
        metric_name: str,
        value: float,
        last_trace_id: str | None,
    ) -> None:
        """Upsert a per-conversation metric score (multiple metrics merge into one row)."""
        if conv_id not in self._mt_conv_rows:
            self._mt_conv_rows[conv_id] = {
                "conversation_id": conv_id,
                "pattern_type": pattern_type,
                "last_trace_id": last_trace_id or "",
            }
        self._mt_conv_rows[conv_id][metric_name] = round(value, 4)

    def record_multiturn_turn_score(
        self,
        conv_id: str,
        turn_number: int,
        user_message: str,
        answer: str,
        metric_name: str,
        value: float,
        trace_id: str | None,
    ) -> None:
        """Upsert a per-turn metric score (multiple metrics merge into one row)."""
        key = (conv_id, turn_number)
        if key not in self._mt_turn_rows:
            self._mt_turn_rows[key] = {
                "conversation_id": conv_id,
                "turn_number": turn_number,
                "user_message": user_message,
                "answer": answer,
                "trace_id": trace_id or "",
            }
        self._mt_turn_rows[key][metric_name] = round(value, 4)

    def record_summary(
        self,
        suite: str,
        metric: str,
        value: float,
        threshold: float,
        *,
        ceiling: bool = False,
        expected_llm_calls: int | None = None,
        actual_traces: int | None = None,
        failed_traces: int | None = None,
        scoring_errors: int | None = None,
    ) -> None:
        """Append one aggregated-mean row to the summary sheet.

        Args:
            ceiling: If True the threshold is an upper bound (value <= threshold
                means pass). Default False (value >= threshold means pass).
        """
        passed = value <= threshold if ceiling else value >= threshold
        self._summary_rows.append(
            {
                "suite": suite,
                "metric": metric,
                "value": round(value, 4),
                "threshold": threshold,
                "passed": passed,
                "run_name": self._run_name,
                "expected_llm_calls": expected_llm_calls,
                "actual_traces": actual_traces,
                "failed_traces": failed_traces,
                "scoring_errors": scoring_errors,
            }
        )

    def record_metadata(self, **kwargs: int | str) -> None:
        """Store eval run metadata (dataset sizes, totals).

        Merged into the summary CSV as a special ``suite=metadata`` row.
        """
        self._metadata.update(kwargs)

    def export(self) -> list[Path]:
        """Write up to four CSVs and return their paths."""
        import pandas as pd

        timestamp = self._run_name.replace("eval-run-", "")
        written: list[Path] = []

        if self._st_base:
            df = pd.DataFrame(self._st_base)
            for metric_name, values in self._st_metrics.items():
                if len(values) == len(df):
                    df[metric_name] = values
            path = self._output_dir / f"eval_single_turn_{timestamp}.csv"
            df.to_csv(path, index=False)
            written.append(path)

        if self._mt_conv_rows:
            df = pd.DataFrame(list(self._mt_conv_rows.values()))
            path = self._output_dir / f"eval_multiturn_conv_{timestamp}.csv"
            df.to_csv(path, index=False)
            written.append(path)

        if self._mt_turn_rows:
            df = pd.DataFrame(list(self._mt_turn_rows.values()))
            path = self._output_dir / f"eval_multiturn_turn_{timestamp}.csv"
            df.to_csv(path, index=False)
            written.append(path)

        if self._summary_rows:
            rows = list(self._summary_rows)
            if self._metadata:
                # Append a special metadata row with dataset sizes and run info
                meta_row = {
                    "suite": "metadata",
                    "metric": "run_info",
                    "run_name": self._run_name,
                }
                meta_row.update(self._metadata)
                rows.append(meta_row)
            df = pd.DataFrame(rows)
            path = self._output_dir / f"eval_summary_{timestamp}.csv"
            df.to_csv(path, index=False)
            written.append(path)

        return written


@pytest.fixture(scope="session")
def eval_csv_exporter(eval_run_name):
    """CSV export handle — yields ``None`` when ``EVAL_EXPORT_CSV`` is not set.

    Enable with:
        EVAL_EXPORT_CSV=1 uv run pytest -m evaluation -v
        # or via Makefile:
        make run-eval-csv

    Output directory defaults to ``reports/``; override with ``EVAL_CSV_DIR``.
    """
    if not os.getenv("EVAL_EXPORT_CSV"):
        yield None
        return
    output_dir = Path(os.getenv("EVAL_CSV_DIR", "reports"))
    output_dir.mkdir(parents=True, exist_ok=True)
    exporter = EvalCSVExporter(output_dir, eval_run_name)
    yield exporter
    paths = exporter.export()
    for p in paths:
        logger.info("CSV exported: %s", p)


# ---------------------------------------------------------------------------
# Session-level prerequisites guard
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="session")
def _override_settings_for_eval():
    """Bind eval-specific settings to the pytest session (not the Makefile).

    Tags all Langfuse traces with environment="eval". Runs before any
    fixture that imports rag_api.services.ai, which builds chat/embedding
    singletons from Settings at import time.
    """
    mp = pytest.MonkeyPatch()
    mp.setenv("LANGFUSE_TRACING_ENVIRONMENT", "eval")
    from rag_api.config import get_settings

    get_settings.cache_clear()
    yield
    mp.undo()
    get_settings.cache_clear()


@pytest.fixture(autouse=True, scope="session")
def _require_eval_prerequisites(_override_settings_for_eval):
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
def eval_db_session_factory(eval_async_engine):
    return async_sessionmaker(eval_async_engine, expire_on_commit=False)


# ---------------------------------------------------------------------------
# AI models
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def eval_ragas_llm():
    from rag_api.services.ai import chat_model_eval

    return SanitizingChatModel(inner=chat_model_eval)


@pytest.fixture(scope="session")
def eval_ragas_embeddings():
    from rag_api.services.ai import get_ragas_eval_embeddings

    return get_ragas_eval_embeddings()


@pytest.fixture(scope="session", autouse=True)
def _configure_eval_logging():
    """Configure ragas and HTTP client log verbosity from Settings().LOG_LEVEL.

    With LOG_LEVEL=DEBUG (e.g. ``LOG_LEVEL=DEBUG make run-eval``), ragas
    executor traces, per-scoring-call details, and HTTP request logs become
    visible — essential for diagnosing hangs or unexpected failures.
    Default INFO level is quiet enough for normal runs.
    """
    from rag_api.config import Settings

    level_str = Settings().LOG_LEVEL.upper()
    level = getattr(logging, level_str, logging.INFO)
    for name in ("ragas", "ragas.executor", "ragas.metrics", "httpx", "openai"):
        logging.getLogger(name).setLevel(level)


@pytest.fixture(scope="session", autouse=True)
def _patch_ragas_executor_logging():
    """Make Ragas executor log full tracebacks and error details on scoring errors.

    By default ragas.executor logs ``exc_info=False``, which swallows the
    traceback. This patch flips it to ``exc_info=True`` and also tries to log
    available attributes of the exception (like status codes or response bodies
    from AI provider SDKs) to help diagnose why a call failed.
    """
    import numpy as np
    from ragas.executor import Executor

    _orig = Executor.wrap_callable_with_index

    def _verbose_wrap(self, callable, counter):
        import typing as t

        async def wrapped(*args, **kwargs) -> t.Tuple[int, t.Any]:
            try:
                result = await callable(*args, **kwargs)
                return counter, result
            except Exception as e:
                if self.raise_exceptions:
                    raise
                _exec_logger = logging.getLogger("ragas.executor")

                # Try to extract useful attributes from common AI SDK errors
                error_details = []
                for attr in ["status_code", "code", "message", "body"]:
                    if hasattr(e, attr):
                        val = getattr(e, attr)
                        error_details.append(f"{attr}={val!r}")

                detail_str = f" ({', '.join(error_details)})" if error_details else ""

                _exec_logger.error(
                    "Exception raised in Job[%s]: %s(%s)%s",
                    counter,
                    type(e).__name__,
                    e,
                    detail_str,
                    exc_info=True,
                )
                return counter, np.nan

        return wrapped

    Executor.wrap_callable_with_index = _verbose_wrap
    yield
    Executor.wrap_callable_with_index = _orig


def aggregate_score(result, metric_name: str) -> float:
    """Extract a scalar mean score from a Ragas EvaluationResult.

    In current Ragas, ``result[metric_name]`` returns the per-row list, not a
    float — this helper returns the mean over non-null rows.
    """
    df = result.to_pandas()
    if metric_name not in df.columns:
        return 0.0
    series = df[metric_name].dropna()
    n_total = len(df)
    n_valid = len(series)
    if n_valid < n_total:
        logger.warning(
            "Metric %s: only %d/%d samples successfully scored. "
            "Result may be skewed by failed scoring tasks.",
            metric_name,
            n_valid,
            n_total,
        )
    if n_valid == 0:
        return 0.0
    return float(series.mean())


# ---------------------------------------------------------------------------
# Vector store — reads from the "rag_eval" collection, no seeding
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
async def eval_vector_store(eval_async_engine, eval_settings, eval_manifest):
    """Eval vector store — uses prod embedding_model, only collection differs."""
    from rag_api.services.ai import embedding_model
    from rag_api.services.vector_store import open_vector_store

    collection = eval_manifest.get("collection", "rag_eval")
    return await open_vector_store(
        eval_async_engine,
        embedding_model,
        collection,
        eval_settings.AI_SERVICE_EMBEDDING_DIMENSIONS,
    )


# ---------------------------------------------------------------------------
# RAGAssistant
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def eval_assistant(
    eval_vector_store,
    eval_db_session_factory,
    eval_settings,
    eval_langfuse_client,
):
    """RAGAssistant built through the same helper prod uses.

    The only eval-specific twist is the chat model: Ragas metrics (notably
    answer_relevancy) raise LLMDidNotFinishException on Azure OpenAI when
    streaming is on and max_tokens defaults to a low cap. We build a dedicated
    general-tier model with those knobs overridden via create_chat_model.

    Intentional omissions (same as prod when unauthenticated):
        - checkpointer: default MemorySaver — eval threads are ephemeral.
        - store: None — eval has no user identity, so load_memories
          short-circuits to empty user_memory_context.
    """
    from langfuse.langchain import CallbackHandler

    from rag_api.dependencies import build_rag_assistant
    from rag_api.services.ai import create_chat_model

    eval_chat_model = create_chat_model(
        eval_settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME,
        streaming=False,
        max_tokens=20000,
        timeout=180,
        max_retries=5,
        **eval_settings.AI_SERVICE_CHAT_OPTIONS,
    )

    lf_client = eval_langfuse_client["client"] if eval_langfuse_client else None
    callback_handler = CallbackHandler() if eval_langfuse_client else None

    return build_rag_assistant(
        vector_store=eval_vector_store,
        db_session_factory=eval_db_session_factory,
        chat_model=eval_chat_model,
        callback_handler=callback_handler,
        langfuse_client=lf_client,
    )


# ---------------------------------------------------------------------------
# Evaluation dataset
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def eval_dataset() -> list[dict]:
    """Load Q&A pairs from the configured dataset file (default: eval_dataset_silver.json).

    Override with EVAL_DATASET_FILE env var, e.g.:
        EVAL_DATASET_FILE=eval_dataset_own.json make run-eval
    """
    dataset_name = _SILVER_PATH.name
    if not _SILVER_PATH.exists():
        pytest.skip(
            f"Dataset not found: {dataset_name}. "
            "Run: make generate-eval-data (or make generate-own-eval-data)\n"
            "  (requires real AI credentials)"
        )
    data = json.loads(_SILVER_PATH.read_text(encoding="utf-8"))
    pairs = data.get("pairs", [])
    if not pairs:
        pytest.skip(f"{dataset_name} is empty — re-run the generate target")
    return pairs


# ---------------------------------------------------------------------------
# Langfuse client (optional — for logging experiment runs)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def eval_langfuse_client(eval_settings, eval_run_name):
    """Langfuse handle for the evaluation run.

    Returns a dict ``{"client", "run_span", "trace_id", "session_id", "run_name"}``
    or ``None``.

    A real top-level span is created via ``client.start_observation`` (NOT
    ``start_as_current_observation``) so aggregated run-level scores have a
    concrete trace to attach to, while per-question CallbackHandler traces are
    not forced to nest under it (``start_observation`` does not set the current
    OTEL context, preserving the original behavior: one trace per question).

    The run span's trace carries ``session_id == run_name``, so the aggregated
    scores — which ``span.score_trace()`` attaches to that trace, not to a
    session — are reachable from Langfuse's Sessions view via the run trace.
    Per-conversation sessions (keyed on ``thread_id``) are unaffected.

    Under SDK v4 the run span gets its session id and tags from
    ``propagate_attributes()``, which replaced the removed ``span.update_trace()``.
    Spans inherit propagated attributes at creation time, so the context is
    closed again as soon as the run span exists — leaving it open would re-session
    every per-question trace onto the run.

    Enable with:
        EVAL_LANGFUSE=1 uv run pytest -m evaluation -v
        # or via Makefile:
        make run-eval-langfuse
    """
    if not os.getenv("EVAL_LANGFUSE") or not _has_real_langfuse():
        yield None
        return

    from langfuse import Langfuse, propagate_attributes

    # LANGFUSE_TRACING_ENVIRONMENT is forced to "eval" by the autouse
    # _override_settings_for_eval fixture, isolating evaluation runs in the
    # Langfuse UI from dev / prod / e2e traffic. Built before eval_assistant
    # constructs its CallbackHandler, so the handler inherits this environment
    # via langfuse.get_client() (zero-arg lookup against the resource manager).
    client = Langfuse(
        public_key=eval_settings.LANGFUSE_PUBLIC_KEY,
        secret_key=eval_settings.LANGFUSE_SECRET_KEY,
        host=str(eval_settings.LANGFUSE_HOST),
        environment=eval_settings.LANGFUSE_TRACING_ENVIRONMENT,
    )
    run_name = eval_run_name
    run_span = None
    trace_id = None
    try:
        # Tag the run span so it's filterable alongside per-conversation traces.
        # The propagation scope only has to cover the span's creation.
        with propagate_attributes(
            session_id=run_name,
            tags=[f"eval_run:{run_name}", "eval"],
        ):
            run_span = client.start_observation(
                as_type="span",
                name=run_name,
                metadata={
                    "eval_run": run_name,
                    "kind": "eval-run-aggregate",
                },
            )
        trace_id = run_span.trace_id
    except Exception:
        # If the span can't be created, fall back to a phantom id so tests
        # don't crash — scores will still post (just anchored loosely).
        trace_id = Langfuse.create_trace_id(seed=run_name)

    try:
        yield {
            "client": client,
            "run_span": run_span,
            "trace_id": trace_id,
            "session_id": run_name,
            "run_name": run_name,
        }
    finally:
        if run_span is not None:
            try:
                run_span.update(output={"status": "completed"})
                run_span.end()
            except Exception:
                pass
        try:
            client.flush()
        except Exception:
            pass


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
# Shared context helpers
# ---------------------------------------------------------------------------


def _dedup_context_summaries(docs: list) -> list[str]:
    """Format active_context docs into context strings for Ragas, mirroring _format_active_context.

    Groups chunks by source_url so the Source metadata header is emitted once per source,
    and the [Resumen: ...] summary prefix is kept only on the first chunk per source.
    Returns one string per source group — exactly what the generate node sends to the LLM.
    """
    from rag_api.services.indexing import (
        CHUNK_METADATA_PREFIX_RE,
        CHUNK_SUMMARY_PREFIX_RE,
    )

    def _strip_prefixes(text: str) -> str:
        text = CHUNK_METADATA_PREFIX_RE.sub("", text, count=1)
        text = CHUNK_SUMMARY_PREFIX_RE.sub("", text, count=1)
        return text

    source_order: list[str] = []
    chunks_by_source: dict[str, list] = {}
    no_source_chunks: list = []

    for cd in docs:
        if not cd.page_content:
            continue
        src = cd.metadata.get("source_url", "") if hasattr(cd, "metadata") else ""
        if src:
            if src not in chunks_by_source:
                source_order.append(src)
                chunks_by_source[src] = []
            chunks_by_source[src].append(cd)
        else:
            no_source_chunks.append(cd)

    result = []
    for src in source_order:
        chunks = chunks_by_source[src]
        header = f"Source: {chunks[0].metadata}"
        chunk_texts = [
            _strip_prefixes(cd.page_content) if i > 0 else cd.page_content
            for i, cd in enumerate(chunks)
        ]
        result.append(header + "\n" + "\n\n".join(chunk_texts))
    for cd in no_source_chunks:
        result.append(f"Source: {cd.metadata}\n{cd.page_content}")

    return result


# ---------------------------------------------------------------------------
# Multi-turn helpers
# ---------------------------------------------------------------------------


async def replay_conversation(
    assistant, conversation: dict, eval_run_name: str | None = None
) -> dict:
    """Replay a multi-turn conversation through ChatSession (the prod code path).

    Driving the conversation through ChatSession (rather than calling
    RAGAssistant.invoke directly) ensures eval exercises the same composition
    as a real HTTP request and inherits its Langfuse callback wiring for free.

    If ``eval_run_name`` is provided, each LangGraph invocation is tagged with
    ``eval_run:<name>`` and carries ``eval_run`` in its metadata, so traces of
    this conversation are discoverable alongside other traces from the same
    eval run via a single Langfuse tag filter.
    """
    from uuid import uuid4

    from rag_api.services.chat import ChatSession

    extra_metadata = {"eval_run": eval_run_name} if eval_run_name else None
    extra_tags = [f"eval_run:{eval_run_name}", "eval"] if eval_run_name else None

    chat_session = ChatSession(
        assistant=assistant,
        thread_id=str(uuid4()),
        extra_metadata=extra_metadata,
        extra_tags=extra_tags,
    )

    all_turns = [t for t in conversation.get("turns", []) if t.get("user_message", "")]
    total_turns = len(all_turns)
    turns_data = []
    prior_turns: list[str] = []
    for turn_idx, turn in enumerate(all_turns, 1):
        user_message = turn.get("user_message", "")

        logger.info(
            "[replay] turn %d/%d: %s…",
            turn_idx,
            total_turns,
            user_message[:60],
        )
        try:
            last_message, _sources, trace_id = await chat_session.ask(user_message)
        except Exception as exc:
            turns_data.append(
                {
                    "turn_number": turn.get("turn_number", 0),
                    "user_message": user_message,
                    "answer": "",
                    "contexts": [],
                    "conversation_history": list(prior_turns),
                    "trace_id": None,
                    "error": str(exc),
                    "reference_answer": turn.get("reference_answer", ""),
                    "reference_topics": turn.get("reference_topics", []),
                    "expected_retrieval": turn.get("expected_retrieval", True),
                }
            )
            continue

        docs = await chat_session.get_active_context()
        contexts = _dedup_context_summaries(docs)
        answer = str(last_message.content)
        state = await assistant.graph.aget_state(chat_session.graph_config)

        turns_data.append(
            {
                "turn_number": turn.get("turn_number", 0),
                "user_message": user_message,
                "answer": answer,
                "route": state.values["route_decision"],
                "contexts": contexts,
                "conversation_history": list(prior_turns),
                "trace_id": trace_id,
                "error": None,
                "reference_answer": turn.get("reference_answer", ""),
                "reference_topics": turn.get("reference_topics", []),
                "expected_retrieval": turn.get("expected_retrieval", True),
            }
        )
        prior_turns.append(f"User: {user_message}\nAssistant: {answer}")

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

    turns = replayed.get("turns", [])
    last_answer = turns[-1].get("reference_answer", "") if turns else ""
    reference = (
        f"The user's goal: {replayed.get('conversation_goal', '')}\n"
        f"Expected final answer: {last_answer}"
    )

    return MultiTurnSample(
        user_input=ragas_messages,
        reference=reference,
        reference_topics=replayed.get("reference_topics", []),
    )
