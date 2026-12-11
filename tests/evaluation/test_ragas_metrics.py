"""
Ragas quality gate tests for the RAG pipeline.

These tests measure faithfulness, answer relevancy, context recall, context
precision, and answer correctness against the silver eval dataset, using the
"rag_eval" database collection seeded by scripts/seed_database.py.

Run:
    make run-eval
    # or:
    uv run pytest -m evaluation -v

Prerequisites:
    make generate-samples      # once
    make seed-eval-db          # once (or when content/model changes)
    make generate-eval-data    # once (or when corpus changes)
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from tests.evaluation.conftest import (
    EVAL_CONCURRENCY,
    _dedup_context_summaries,
    aggregate_score,
)

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.evaluation

# Quality thresholds — tighten as the corpus and model improve
_FAITHFULNESS_THRESHOLD = 0.80
# Low by nature: the metric guesses the question from the answer, and a short correct
# answer ("0.05") does not reveal a detailed question. Runs gave 0.59 to 0.63.
_ANSWER_RELEVANCY_THRESHOLD = 0.50
_CONTEXT_RECALL_THRESHOLD = 0.80
_CONTEXT_PRECISION_THRESHOLD = 0.80
_ANSWER_CORRECTNESS_THRESHOLD = 0.60

# Minimum critical floor for individual pairs (warning only)
_CRITICAL_FLOOR = 0.30

# Concurrency limit for parallel RAG inference (Azure OpenAI rate-limit guard)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _run_assistant(
    assistant, question: str, eval_run_name: str | None = None
) -> tuple[str, list[str], str | None]:
    """
    Run a single question through ChatSession (the prod code path).

    If ``eval_run_name`` is provided, the LangGraph invocation is tagged with
    ``eval_run:<name>`` so the resulting Langfuse trace is filterable alongside
    every other trace from the same eval run.

    Returns:
        (answer_text, retrieved_context_strings, per_question_trace_id)
    """
    from rag_api.services.chat import ChatSession

    extra_metadata = {"eval_run": eval_run_name} if eval_run_name else None
    extra_tags = [f"eval_run:{eval_run_name}", "eval"] if eval_run_name else None

    chat_session = ChatSession(
        assistant=assistant,
        extra_metadata=extra_metadata,
        extra_tags=extra_tags,
    )

    last_message, _sources, trace_id = await chat_session.ask(question)
    docs = await chat_session.get_active_context()
    contexts = _dedup_context_summaries(docs)

    return str(last_message.content), contexts, trace_id


async def _collect_responses(
    assistant,
    pairs: list[dict],
    max_pairs: int = 30,
    eval_run_name: str | None = None,
    concurrency: int = EVAL_CONCURRENCY,
) -> tuple[list[str], list[str], list[list[str]], list[str], list[str | None]]:
    """
    Run the assistant against the eval dataset and collect responses concurrently.

    Questions are run in parallel (bounded by ``concurrency``) to reduce wall
    time — same pattern as multi-turn replay.

    Returns:
        (questions, answers, contexts_per_question, ground_truths, trace_ids)
    """
    sample = pairs[:max_pairs]
    semaphore = asyncio.Semaphore(concurrency)

    async def _run_one(pair):
        question = pair.get("question", "")
        reference = pair.get("reference", "")
        if not question or not reference:
            return None
        async with semaphore:
            try:
                answer, contexts, trace_id = await _run_assistant(
                    assistant, question, eval_run_name=eval_run_name
                )
                logger.debug(
                    "Q: %s | A (len=%d) | C count=%d",
                    question[:60],
                    len(answer),
                    len(contexts),
                )
                return (
                    question,
                    answer,
                    contexts
                    if contexts
                    else [""],  # Ragas requires at least one context string
                    reference,
                    trace_id,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to run assistant for question '%s': %s", question[:60], exc
                )
                return None

    # asyncio.gather preserves input order so lists stay aligned
    raw = await asyncio.gather(*[_run_one(pair) for pair in sample])
    questions, answers, contexts_list, ground_truths, trace_ids = [], [], [], [], []
    for r in raw:
        if r is not None:
            q, a, c, gt, tid = r
            questions.append(q)
            answers.append(a)
            contexts_list.append(c)
            ground_truths.append(gt)
            trace_ids.append(tid)

    return questions, answers, contexts_list, ground_truths, trace_ids


def _build_ragas_dataset(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
):
    """Build a Ragas-compatible HuggingFace Dataset."""
    from datasets import Dataset

    return Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )


def _log_score_distribution(metric_name: str, df, column: str) -> None:
    """Log per-pair score distribution: min, max, mean, stddev, and critical floor warnings."""
    scores = df[column].dropna()
    if scores.empty:
        return
    logger.info(
        "%s distribution: min=%.3f max=%.3f mean=%.3f stddev=%.3f (n=%d)",
        metric_name,
        scores.min(),
        scores.max(),
        scores.mean(),
        scores.std(),
        len(scores),
    )
    below_floor = df[df[column].notna() & (df[column] < _CRITICAL_FLOOR)]
    if not below_floor.empty:
        logger.warning(
            "%d pair(s) scored below critical floor %.2f for %s:",
            len(below_floor),
            _CRITICAL_FLOOR,
            metric_name,
        )
        for _, row in below_floor.iterrows():
            q = str(row.get("question", row.get("user_input", "")))[:80]
            logger.warning("  %.3f — %s", row[column], q)


def _log_per_question_scores(
    langfuse_handle,
    df,
    column: str,
    trace_ids: list[str | None],
) -> None:
    """Attach one Langfuse score per question, on its own trace.

    Lets you click into a specific question's trace in the UI and see exactly
    which metric value it earned — invaluable for debugging quality regressions.
    """
    from pandas import isna

    if langfuse_handle is None:
        return
    client = langfuse_handle["client"]
    try:
        for row_idx, value in enumerate(df[column].tolist()):
            if row_idx >= len(trace_ids):
                break
            trace_id = trace_ids[row_idx]
            if trace_id is None or value is None or isna(value):
                continue
            try:
                fvalue = float(value)
            except (TypeError, ValueError):
                continue
            client.create_score(
                trace_id=trace_id,
                name=f"ragas_{column}",
                value=fvalue,
            )
        client.flush()
    except Exception as exc:
        logger.warning("Failed to log per-question scores for %s: %s", column, exc)


def _log_experiment_to_langfuse(langfuse_handle, scores: dict, eval_run_name) -> None:
    """Log evaluation scores to Langfuse.

    Scores are attached to both the real run-level trace and the run session,
    so they're discoverable from the run trace drill-down and from the
    Sessions view.
    """
    run_name = eval_run_name
    if langfuse_handle is None:
        return
    client = langfuse_handle["client"]
    run_span = langfuse_handle.get("run_span")
    if run_span is None:
        return
    try:
        for metric_name, value in scores.items():
            if value is None:
                continue
            run_span.score_trace(
                name=f"ragas_{metric_name}",
                value=float(value),
                comment=f"Eval run: {run_name}",
            )
        client.flush()
        logger.info("Langfuse experiment run logged: %s", run_name)
    except Exception as exc:
        logger.warning("Failed to log to Langfuse: %s", exc)


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


@pytest.mark.evaluation
class TestRagasQuality:
    """Ragas quality gate tests — all run against the seeded 'rag_eval' collection."""

    @pytest.fixture(scope="class")
    async def responses(
        self, eval_assistant, eval_dataset, eval_csv_exporter, eval_run_name
    ):
        """
        Collect assistant responses for all eval pairs once per test class.
        Shared across individual metric tests to avoid redundant API calls.

        When ``EVAL_USE_CACHE=1`` is set and a cache file exists, inference is
        skipped entirely — cached answers and contexts are returned directly.
        On a cache miss the live inference runs and the result is saved for the
        next run. ``trace_ids`` are cleared (set to ``None``) on a cache hit so
        that stale Langfuse traces from a previous run are not polluted with new
        scores.
        """
        from tests.evaluation.conftest import (
            _ST_CACHE_FILE,
            load_response_cache,
            save_response_cache,
        )

        # ── Cache hit path ────────────────────────────────────────────────
        cached = load_response_cache(_ST_CACHE_FILE)
        if cached is not None:
            questions = cached.get("questions", [])
            assert len(questions) >= 5, (
                f"Cached single-turn responses has only {len(questions)} entries "
                "(minimum 5 required) — delete the cache file and re-run without EVAL_USE_CACHE"
            )
            # Nullify stale trace ids — Ragas scores must not attach to old traces
            result = {
                "questions": questions,
                "answers": cached.get("answers", []),
                "contexts": cached.get("contexts", []),
                "ground_truths": cached.get("ground_truths", []),
                "trace_ids": [None] * len(questions),
            }
            if eval_csv_exporter:
                type_map = {
                    p["question"]: p.get("metadata", {}).get("type", "simple")
                    for p in eval_dataset
                }
                question_types = [type_map.get(q, "simple") for q in questions]
                eval_csv_exporter.record_single_turn_base(
                    questions,
                    result["ground_truths"],
                    result["answers"],
                    result["trace_ids"],
                    question_types,
                )
                eval_csv_exporter.record_metadata(
                    dataset_single_turn_pairs=len(eval_dataset),
                    dataset_single_turn_sampled=len(questions),
                    single_turn_failed_traces=0,
                    single_turn_rag_llm_calls=0,  # 0 — loaded from cache
                )
            return result

        # ── Cache miss path — run live inference ─────────────────────────
        (
            questions,
            answers,
            contexts,
            ground_truths,
            trace_ids,
        ) = await _collect_responses(
            eval_assistant,
            eval_dataset,
            max_pairs=30,
            eval_run_name=eval_run_name,
        )
        assert len(questions) >= 5, (
            f"Only {len(questions)} successful responses collected (minimum 5 required) — "
            "check eval_assistant and eval dataset"
        )
        if eval_csv_exporter:
            type_map = {
                p["question"]: p.get("metadata", {}).get("type", "simple")
                for p in eval_dataset
            }
            question_types = [type_map.get(q, "simple") for q in questions]
            eval_csv_exporter.record_single_turn_base(
                questions, ground_truths, answers, trace_ids, question_types
            )
            n_failed = len([t for t in trace_ids if t is None])
            eval_csv_exporter.record_metadata(
                dataset_single_turn_pairs=len(eval_dataset),
                dataset_single_turn_sampled=len(questions),
                single_turn_failed_traces=n_failed,
                single_turn_rag_llm_calls=len(questions) * 2,
            )
        result = {
            "questions": questions,
            "answers": answers,
            "contexts": contexts,
            "ground_truths": ground_truths,
            "trace_ids": trace_ids,
        }
        save_response_cache(
            _ST_CACHE_FILE,
            {
                "questions": questions,
                "answers": answers,
                "contexts": contexts,
                "ground_truths": ground_truths,
                "trace_ids": trace_ids,
            },
        )
        return result

    @pytest.fixture(scope="class")
    async def ragas_results(self, responses, eval_ragas_llm, eval_ragas_embeddings):
        """
        Run ALL five Ragas metrics in a single aevaluate() call.

        Uses the async aevaluate() to avoid the nested-asyncio deadlock that
        occurs when the synchronous evaluate() is called inside a running
        pytest-asyncio event loop (Executor.results() calls asyncio.run() via
        nest_asyncio, which blocks the outer loop's I/O, causing a hang).

        Batching avoids five separate API-call loops over the same dataset and
        eliminates the redundant re-evaluation in test_per_question_type_breakdown.
        Each individual metric test reads its slice from this shared result.
        """
        from ragas import aevaluate
        from ragas.metrics import (
            answer_correctness,
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
        from ragas.run_config import RunConfig

        faithfulness.llm = eval_ragas_llm
        answer_relevancy.llm = eval_ragas_llm
        answer_relevancy.embeddings = eval_ragas_embeddings
        context_recall.llm = eval_ragas_llm
        context_precision.llm = eval_ragas_llm
        answer_correctness.llm = eval_ragas_llm

        dataset = _build_ragas_dataset(
            responses["questions"],
            responses["answers"],
            responses["contexts"],
            responses["ground_truths"],
        )
        return await aevaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_recall,
                context_precision,
                answer_correctness,
            ],
            embeddings=eval_ragas_embeddings,
            run_config=RunConfig(
                max_workers=EVAL_CONCURRENCY, timeout=900, max_retries=3
            ),
        )

    async def test_faithfulness_above_threshold(
        self,
        responses,
        ragas_results,
        eval_langfuse_client,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Faithfulness: does the answer contain only claims supported by the retrieved context?
        """
        score = aggregate_score(ragas_results, "faithfulness")
        logger.info(
            "Faithfulness: %.3f (threshold=%.2f)", score, _FAITHFULNESS_THRESHOLD
        )

        df = ragas_results.to_pandas()
        _log_score_distribution("Faithfulness", df, "faithfulness")
        _log_per_question_scores(
            eval_langfuse_client,
            df,
            "faithfulness",
            responses["trace_ids"],
        )
        _log_experiment_to_langfuse(
            eval_langfuse_client, {"faithfulness": score}, eval_run_name
        )
        if eval_csv_exporter:
            eval_csv_exporter.record_single_turn_metric(
                "faithfulness", df["faithfulness"].tolist()
            )
            n = len(responses["questions"])
            n_valid = df["faithfulness"].notna().sum()
            eval_csv_exporter.record_summary(
                "single_turn",
                "faithfulness",
                score,
                _FAITHFULNESS_THRESHOLD,
                expected_llm_calls=n,
                actual_traces=int(n_valid),
                scoring_errors=n - int(n_valid),
            )

        assert score >= _FAITHFULNESS_THRESHOLD, (
            f"Faithfulness {score:.3f} is below threshold {_FAITHFULNESS_THRESHOLD}. "
            "Check retrieved context quality and the generate prompt."
        )

    async def test_answer_relevancy_above_threshold(
        self,
        responses,
        ragas_results,
        eval_langfuse_client,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Answer Relevancy: is the answer relevant to the question (not evasive or off-topic)?
        """
        score = aggregate_score(ragas_results, "answer_relevancy")
        logger.info(
            "Answer Relevancy: %.3f (threshold=%.2f)",
            score,
            _ANSWER_RELEVANCY_THRESHOLD,
        )

        df = ragas_results.to_pandas()
        _log_score_distribution("Answer Relevancy", df, "answer_relevancy")
        _log_per_question_scores(
            eval_langfuse_client,
            df,
            "answer_relevancy",
            responses["trace_ids"],
        )
        _log_experiment_to_langfuse(
            eval_langfuse_client, {"answer_relevancy": score}, eval_run_name
        )
        if eval_csv_exporter:
            eval_csv_exporter.record_single_turn_metric(
                "answer_relevancy", df["answer_relevancy"].tolist()
            )
            n = len(responses["questions"])
            n_valid = df["answer_relevancy"].notna().sum()
            eval_csv_exporter.record_summary(
                "single_turn",
                "answer_relevancy",
                score,
                _ANSWER_RELEVANCY_THRESHOLD,
                expected_llm_calls=n,
                actual_traces=int(n_valid),
                scoring_errors=n - int(n_valid),
            )

        assert score >= _ANSWER_RELEVANCY_THRESHOLD, (
            f"Answer relevancy {score:.3f} is below threshold {_ANSWER_RELEVANCY_THRESHOLD}. "
            "Check the RAG retrieval quality and generate prompt."
        )

    async def test_context_recall_above_threshold(
        self,
        responses,
        ragas_results,
        eval_langfuse_client,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Context Recall: does the retrieved context contain the information needed to answer?
        """
        score = aggregate_score(ragas_results, "context_recall")
        logger.info(
            "Context Recall: %.3f (threshold=%.2f)", score, _CONTEXT_RECALL_THRESHOLD
        )

        df = ragas_results.to_pandas()
        _log_score_distribution("Context Recall", df, "context_recall")
        _log_per_question_scores(
            eval_langfuse_client,
            df,
            "context_recall",
            responses["trace_ids"],
        )
        _log_experiment_to_langfuse(
            eval_langfuse_client, {"context_recall": score}, eval_run_name
        )
        if eval_csv_exporter:
            eval_csv_exporter.record_single_turn_metric(
                "context_recall", df["context_recall"].tolist()
            )
            n = len(responses["questions"])
            n_valid = df["context_recall"].notna().sum()
            eval_csv_exporter.record_summary(
                "single_turn",
                "context_recall",
                score,
                _CONTEXT_RECALL_THRESHOLD,
                expected_llm_calls=n,
                actual_traces=int(n_valid),
                scoring_errors=n - int(n_valid),
            )

        assert score >= _CONTEXT_RECALL_THRESHOLD, (
            f"Context recall {score:.3f} is below threshold {_CONTEXT_RECALL_THRESHOLD}. "
            "Check the hybrid retriever (dense + BM25 + RRF) configuration."
        )

    async def test_context_precision_above_threshold(
        self,
        responses,
        ragas_results,
        eval_langfuse_client,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Context Precision: are the retrieved documents actually relevant to the question?
        Complements Context Recall — measures retrieval precision.
        """
        score = aggregate_score(ragas_results, "context_precision")
        logger.info(
            "Context Precision: %.3f (threshold=%.2f)",
            score,
            _CONTEXT_PRECISION_THRESHOLD,
        )

        df = ragas_results.to_pandas()
        _log_score_distribution("Context Precision", df, "context_precision")
        _log_per_question_scores(
            eval_langfuse_client,
            df,
            "context_precision",
            responses["trace_ids"],
        )
        _log_experiment_to_langfuse(
            eval_langfuse_client, {"context_precision": score}, eval_run_name
        )
        if eval_csv_exporter:
            eval_csv_exporter.record_single_turn_metric(
                "context_precision", df["context_precision"].tolist()
            )
            n = len(responses["questions"])
            n_valid = df["context_precision"].notna().sum()
            eval_csv_exporter.record_summary(
                "single_turn",
                "context_precision",
                score,
                _CONTEXT_PRECISION_THRESHOLD,
                expected_llm_calls=n,
                actual_traces=int(n_valid),
                scoring_errors=n - int(n_valid),
            )

        assert score >= _CONTEXT_PRECISION_THRESHOLD, (
            f"Context precision {score:.3f} is below threshold {_CONTEXT_PRECISION_THRESHOLD}. "
            "Check retrieval relevance — too many irrelevant documents may be returned."
        )

    async def test_answer_correctness_above_threshold(
        self,
        responses,
        ragas_results,
        eval_langfuse_client,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Answer Correctness: does the answer match the ground truth?
        Direct factual accuracy check, not just faithfulness to context.
        """
        score = aggregate_score(ragas_results, "answer_correctness")
        logger.info(
            "Answer Correctness: %.3f (threshold=%.2f)",
            score,
            _ANSWER_CORRECTNESS_THRESHOLD,
        )

        df = ragas_results.to_pandas()
        _log_score_distribution("Answer Correctness", df, "answer_correctness")
        _log_per_question_scores(
            eval_langfuse_client,
            df,
            "answer_correctness",
            responses["trace_ids"],
        )
        _log_experiment_to_langfuse(
            eval_langfuse_client, {"answer_correctness": score}, eval_run_name
        )
        if eval_csv_exporter:
            eval_csv_exporter.record_single_turn_metric(
                "answer_correctness", df["answer_correctness"].tolist()
            )
            n = len(responses["questions"])
            n_valid = df["answer_correctness"].notna().sum()
            eval_csv_exporter.record_summary(
                "single_turn",
                "answer_correctness",
                score,
                _ANSWER_CORRECTNESS_THRESHOLD,
                expected_llm_calls=n,
                actual_traces=int(n_valid),
                scoring_errors=n - int(n_valid),
            )

        assert score >= _ANSWER_CORRECTNESS_THRESHOLD, (
            f"Answer correctness {score:.3f} is below threshold {_ANSWER_CORRECTNESS_THRESHOLD}. "
            "Check ground truth quality and RAG pipeline accuracy."
        )

    async def test_per_question_type_breakdown(
        self, ragas_results, eval_dataset, eval_langfuse_client, eval_run_name
    ):
        """
        Informational breakdown: compare metric scores for single-hop vs multi-hop questions.

        This test never fails — it logs results for observability. Useful for understanding
        where the RAG pipeline struggles before tightening thresholds.

        Reuses the already-computed ragas_results (no extra LLM calls).
        """
        try:
            df = ragas_results.to_pandas()
            type_map = {
                p["question"]: p.get("metadata", {}).get("type", "simple")
                for p in eval_dataset
            }
            # ragas renamed this column to "user_input"; keep both working
            # (same fallback as _warn_low_scores above).
            question_col = "question" if "question" in df.columns else "user_input"
            df["question_type"] = df[question_col].map(type_map).fillna("simple")

            metric_cols = ["faithfulness", "answer_relevancy", "context_recall"]
            logger.info("Per-question-type breakdown:")
            for metric in metric_cols:
                if metric not in df.columns:
                    continue
                breakdown = df.groupby("question_type")[metric].mean().to_dict()
                for q_type, score in sorted(breakdown.items()):
                    logger.info("  %-20s %-20s %.3f", q_type, metric, score)

            all_scores = {}
            for metric in metric_cols:
                if metric not in df.columns:
                    continue
                all_scores[f"{metric}_overall"] = df[metric].mean()
                breakdown = df.groupby("question_type")[metric].mean().to_dict()
                for k, v in breakdown.items():
                    all_scores[f"{metric}_{k}"] = v

            _log_experiment_to_langfuse(eval_langfuse_client, all_scores, eval_run_name)
        except Exception as exc:
            logger.warning("Per-type breakdown failed (non-fatal): %s", exc)
