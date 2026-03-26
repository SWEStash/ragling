"""
Ragas quality gate tests for the RAG pipeline.

These tests measure faithfulness, answer relevancy, context recall, context
precision, and answer correctness against the silver eval dataset, using the
"rag_eval" database collection seeded by scripts/seed_eval_database.py.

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

import logging
from datetime import datetime, timezone

import pytest
from langchain_core.messages import AIMessage

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.evaluation

# Quality thresholds — tighten as the corpus and model improve
_FAITHFULNESS_THRESHOLD = 0.70
_ANSWER_RELEVANCY_THRESHOLD = 0.65
_CONTEXT_RECALL_THRESHOLD = 0.60
_CONTEXT_PRECISION_THRESHOLD = 0.55
_ANSWER_CORRECTNESS_THRESHOLD = 0.50

# Minimum critical floor for individual pairs (warning only)
_CRITICAL_FLOOR = 0.30


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _run_assistant(assistant, question: str) -> tuple[str, list[str]]:
    """
    Invoke the RAGAssistant for a single question.

    Returns:
        (answer_text, retrieved_context_strings)
    """
    from uuid import uuid4

    config = {"configurable": {"thread_id": str(uuid4())}}
    state = await assistant.invoke(question, config=config)

    messages = state.get("messages", [])
    ai_msgs = [m for m in messages if isinstance(m, AIMessage)]
    answer = ai_msgs[-1].content if ai_msgs else ""

    context_index = state.get("context_index", {})
    contexts: list[str] = []
    for docs in context_index.values():
        for doc in docs:
            if doc.page_content:
                contexts.append(doc.page_content)

    return str(answer), contexts


async def _collect_responses(
    assistant, pairs: list[dict], max_pairs: int = 30
) -> tuple[list[str], list[str], list[list[str]], list[str]]:
    """
    Run the assistant against the eval dataset and collect responses.

    Uses at most `max_pairs` pairs to keep eval cost reasonable.

    Returns:
        (questions, answers, contexts_per_question, ground_truths)
    """
    sample = pairs[:max_pairs]
    questions, answers, contexts_list, ground_truths = [], [], [], []

    for pair in sample:
        question = pair.get("question", "")
        reference = pair.get("reference", "")
        if not question or not reference:
            continue
        try:
            answer, contexts = await _run_assistant(assistant, question)
            questions.append(question)
            answers.append(answer)
            contexts_list.append(contexts if contexts else [""])
            ground_truths.append(reference)
            logger.debug(
                "Q: %s | A (len=%d) | C count=%d",
                question[:60],
                len(answer),
                len(contexts),
            )
        except Exception as exc:
            logger.warning(
                "Failed to run assistant for question '%s': %s", question[:60], exc
            )

    return questions, answers, contexts_list, ground_truths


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
    below_floor = df[scores < _CRITICAL_FLOOR]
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


def _log_experiment_to_langfuse(
    langfuse_client,
    scores: dict,
    run_name: str,
) -> None:
    """Log evaluation scores as a Langfuse dataset run (optional)."""
    if langfuse_client is None:
        return
    try:
        for metric_name, value in scores.items():
            langfuse_client.create_score(
                name=f"ragas_{metric_name}",
                value=float(value) if value is not None else 0.0,
                comment=f"Ragas evaluation run: {run_name}",
            )
        langfuse_client.flush()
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
    async def responses(self, eval_assistant, eval_dataset):
        """
        Collect assistant responses for all eval pairs once per test class.
        Shared across individual metric tests to avoid redundant API calls.
        """
        questions, answers, contexts, ground_truths = await _collect_responses(
            eval_assistant, eval_dataset, max_pairs=30
        )
        assert len(questions) >= 5, (
            f"Only {len(questions)} successful responses collected (minimum 5 required) — "
            "check eval_assistant and eval dataset"
        )
        return {
            "questions": questions,
            "answers": answers,
            "contexts": contexts,
            "ground_truths": ground_truths,
        }

    async def test_faithfulness_above_threshold(
        self, responses, eval_chat_model, eval_langfuse_client
    ):
        """
        Faithfulness: does the answer contain only claims supported by the retrieved context?
        Threshold: mean >= 0.70
        """
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import faithfulness

        faithfulness.llm = LangchainLLMWrapper(eval_chat_model)

        dataset = _build_ragas_dataset(
            responses["questions"],
            responses["answers"],
            responses["contexts"],
            responses["ground_truths"],
        )
        result = evaluate(dataset, metrics=[faithfulness])
        score = result["faithfulness"]
        logger.info(
            "Faithfulness: %.3f (threshold=%.2f)", score, _FAITHFULNESS_THRESHOLD
        )

        _log_score_distribution("Faithfulness", result.to_pandas(), "faithfulness")

        _log_experiment_to_langfuse(
            eval_langfuse_client,
            {"faithfulness": score},
            run_name=f"eval-faithfulness-{datetime.now(timezone.utc).date()}",
        )

        assert score >= _FAITHFULNESS_THRESHOLD, (
            f"Faithfulness {score:.3f} is below threshold {_FAITHFULNESS_THRESHOLD}. "
            "Check retrieved context quality and the generate prompt."
        )

    async def test_answer_relevancy_above_threshold(
        self, responses, eval_chat_model, eval_embedding_model, eval_langfuse_client
    ):
        """
        Answer Relevancy: is the answer relevant to the question (not evasive or off-topic)?
        Threshold: mean >= 0.65
        """
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import answer_relevancy

        answer_relevancy.llm = LangchainLLMWrapper(eval_chat_model)
        answer_relevancy.embeddings = LangchainEmbeddingsWrapper(eval_embedding_model)

        dataset = _build_ragas_dataset(
            responses["questions"],
            responses["answers"],
            responses["contexts"],
            responses["ground_truths"],
        )
        result = evaluate(dataset, metrics=[answer_relevancy])
        score = result["answer_relevancy"]
        logger.info(
            "Answer Relevancy: %.3f (threshold=%.2f)",
            score,
            _ANSWER_RELEVANCY_THRESHOLD,
        )

        _log_score_distribution(
            "Answer Relevancy", result.to_pandas(), "answer_relevancy"
        )

        _log_experiment_to_langfuse(
            eval_langfuse_client,
            {"answer_relevancy": score},
            run_name=f"eval-relevancy-{datetime.now(timezone.utc).date()}",
        )

        assert score >= _ANSWER_RELEVANCY_THRESHOLD, (
            f"Answer relevancy {score:.3f} is below threshold {_ANSWER_RELEVANCY_THRESHOLD}. "
            "Check the RAG retrieval quality and generate prompt."
        )

    async def test_context_recall_above_threshold(
        self, responses, eval_chat_model, eval_langfuse_client
    ):
        """
        Context Recall: does the retrieved context contain the information needed to answer?
        Threshold: mean >= 0.60
        """
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import context_recall

        context_recall.llm = LangchainLLMWrapper(eval_chat_model)

        dataset = _build_ragas_dataset(
            responses["questions"],
            responses["answers"],
            responses["contexts"],
            responses["ground_truths"],
        )
        result = evaluate(dataset, metrics=[context_recall])
        score = result["context_recall"]
        logger.info(
            "Context Recall: %.3f (threshold=%.2f)", score, _CONTEXT_RECALL_THRESHOLD
        )

        _log_score_distribution("Context Recall", result.to_pandas(), "context_recall")

        _log_experiment_to_langfuse(
            eval_langfuse_client,
            {"context_recall": score},
            run_name=f"eval-recall-{datetime.now(timezone.utc).date()}",
        )

        assert score >= _CONTEXT_RECALL_THRESHOLD, (
            f"Context recall {score:.3f} is below threshold {_CONTEXT_RECALL_THRESHOLD}. "
            "Check the hybrid retriever (dense + BM25 + RRF) configuration."
        )

    async def test_context_precision_above_threshold(
        self, responses, eval_chat_model, eval_langfuse_client
    ):
        """
        Context Precision: are the retrieved documents actually relevant to the question?
        Complements Context Recall — measures retrieval precision.
        Threshold: mean >= 0.55
        """
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import context_precision

        context_precision.llm = LangchainLLMWrapper(eval_chat_model)

        dataset = _build_ragas_dataset(
            responses["questions"],
            responses["answers"],
            responses["contexts"],
            responses["ground_truths"],
        )
        result = evaluate(dataset, metrics=[context_precision])
        score = result["context_precision"]
        logger.info(
            "Context Precision: %.3f (threshold=%.2f)",
            score,
            _CONTEXT_PRECISION_THRESHOLD,
        )

        _log_score_distribution(
            "Context Precision", result.to_pandas(), "context_precision"
        )

        _log_experiment_to_langfuse(
            eval_langfuse_client,
            {"context_precision": score},
            run_name=f"eval-precision-{datetime.now(timezone.utc).date()}",
        )

        assert score >= _CONTEXT_PRECISION_THRESHOLD, (
            f"Context precision {score:.3f} is below threshold {_CONTEXT_PRECISION_THRESHOLD}. "
            "Check retrieval relevance — too many irrelevant documents may be returned."
        )

    async def test_answer_correctness_above_threshold(
        self, responses, eval_chat_model, eval_langfuse_client
    ):
        """
        Answer Correctness: does the answer match the ground truth?
        Direct factual accuracy check, not just faithfulness to context.
        Threshold: mean >= 0.50
        """
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import answer_correctness

        answer_correctness.llm = LangchainLLMWrapper(eval_chat_model)

        dataset = _build_ragas_dataset(
            responses["questions"],
            responses["answers"],
            responses["contexts"],
            responses["ground_truths"],
        )
        result = evaluate(dataset, metrics=[answer_correctness])
        score = result["answer_correctness"]
        logger.info(
            "Answer Correctness: %.3f (threshold=%.2f)",
            score,
            _ANSWER_CORRECTNESS_THRESHOLD,
        )

        _log_score_distribution(
            "Answer Correctness", result.to_pandas(), "answer_correctness"
        )

        _log_experiment_to_langfuse(
            eval_langfuse_client,
            {"answer_correctness": score},
            run_name=f"eval-correctness-{datetime.now(timezone.utc).date()}",
        )

        assert score >= _ANSWER_CORRECTNESS_THRESHOLD, (
            f"Answer correctness {score:.3f} is below threshold {_ANSWER_CORRECTNESS_THRESHOLD}. "
            "Check ground truth quality and RAG pipeline accuracy."
        )

    async def test_per_question_type_breakdown(
        self,
        responses,
        eval_dataset,
        eval_chat_model,
        eval_embedding_model,
        eval_langfuse_client,
    ):
        """
        Informational breakdown: compare metric scores for single-hop vs multi-hop questions.

        This test never fails — it logs results for observability. Useful for understanding
        where the RAG pipeline struggles before tightening thresholds.
        """
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import answer_relevancy, context_recall, faithfulness

        llm_wrapper = LangchainLLMWrapper(eval_chat_model)
        emb_wrapper = LangchainEmbeddingsWrapper(eval_embedding_model)
        faithfulness.llm = llm_wrapper
        answer_relevancy.llm = llm_wrapper
        answer_relevancy.embeddings = emb_wrapper
        context_recall.llm = llm_wrapper

        type_map = {
            p["question"]: p.get("metadata", {}).get("type", "simple")
            for p in eval_dataset
        }

        dataset = _build_ragas_dataset(
            responses["questions"],
            responses["answers"],
            responses["contexts"],
            responses["ground_truths"],
        )

        try:
            result = evaluate(
                dataset, metrics=[faithfulness, answer_relevancy, context_recall]
            )
            df = result.to_pandas()
            df["question_type"] = df["question"].map(type_map).fillna("simple")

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

            _log_experiment_to_langfuse(
                eval_langfuse_client,
                all_scores,
                run_name=f"eval-breakdown-{datetime.now(timezone.utc).date()}",
            )
        except Exception as exc:
            logger.warning("Per-type breakdown failed (non-fatal): %s", exc)
