"""
Multi-turn conversation quality gate tests for the RAG pipeline.

These tests measure conversation-level quality (topic adherence, conversation
quality) and per-turn decomposed quality (faithfulness, relevancy, retrieval
degradation) against the multi-turn eval dataset, using the "rag_eval"
database collection seeded by scripts/seed_database.py.

Run (as part of the unified evaluation suite):
    make run-eval
    # or just this file:
    uv run pytest tests/evaluation/test_multiturn_metrics.py -m evaluation -v

Prerequisites:
    make generate-samples            # once
    make seed-eval-db                # once (or when content/model changes)
    make generate-multiturn-data     # once (or when corpus changes)
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Coroutine
from typing import Any

import pytest

from tests.evaluation.conftest import EVAL_CONCURRENCY

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.evaluation


# ---------------------------------------------------------------------------
# Conversation-level thresholds
# ---------------------------------------------------------------------------

_TOPIC_ADHERENCE_THRESHOLD = 0.75
_CONVERSATION_QUALITY_THRESHOLD = 0.80

# ---------------------------------------------------------------------------
# Per-turn decomposed thresholds
# ---------------------------------------------------------------------------

_TURN_FAITHFULNESS_THRESHOLD = 0.70
# Lower still than for single questions: "can I get that as a number?" cannot be guessed
# from its answer. The first run gave 0.47.
_TURN_RELEVANCY_THRESHOLD = 0.40
_MAX_RETRIEVAL_DEGRADATION = 0.15
_MIN_LAST_TURNS = 10  # scores that count as "the end of the conversation"
_ROUTING_ACCURACY_THRESHOLD = 0.85

# Warning threshold for individual conversations
_CRITICAL_FLOOR = 0.25

# Maximum conversations to replay (cost control)
_MAX_CONVERSATIONS = 20

# Max failure rate (fail test if more than 20% of scoring tasks fail)
_MAX_SCORING_FAILURE_RATE = 0.20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _score_all(
    items: list,
    score_fn: Callable[[Any], Coroutine[Any, Any, Any]],
    metric_label: str,
) -> list:
    """Run score_fn on every item, a few at a time, keeping their order.

    ``score_fn`` returns ``None`` to skip an item.

    Raises:
        RuntimeError: if the failure rate exceeds _MAX_SCORING_FAILURE_RATE.
    """
    if not items:
        return []
    limit = asyncio.Semaphore(EVAL_CONCURRENCY)

    async def score(item):
        async with limit:
            return await score_fn(item)

    results = await asyncio.gather(*map(score, items), return_exceptions=True)
    failures = [r for r in results if isinstance(r, BaseException)]
    for failure in failures:
        logger.warning("[%s] scoring failed: %r", metric_label, failure)
    failure_rate = len(failures) / len(items)
    valid_results = [
        r for r in results if r is not None and not isinstance(r, BaseException)
    ]

    if failure_rate > _MAX_SCORING_FAILURE_RATE:
        raise RuntimeError(
            f"{metric_label} failure rate {failure_rate:.2f} exceeds "
            f"maximum allowed {_MAX_SCORING_FAILURE_RATE:.2f}. "
            "Check LLM service availability and logs for the underlying cause."
        )

    return valid_results


def _log_mt_score_distribution(metric_name: str, scores: list[float]) -> None:
    """Log score distribution for a multi-turn metric."""
    if not scores:
        return
    import statistics

    mean = statistics.mean(scores)
    stddev = statistics.stdev(scores) if len(scores) > 1 else 0.0
    logger.info(
        "%s distribution: min=%.3f max=%.3f mean=%.3f stddev=%.3f (n=%d)",
        metric_name,
        min(scores),
        max(scores),
        mean,
        stddev,
        len(scores),
    )
    below_floor = [s for s in scores if s < _CRITICAL_FLOOR]
    if below_floor:
        logger.warning(
            "%d conversation(s) scored below critical floor %.2f for %s",
            len(below_floor),
            _CRITICAL_FLOOR,
            metric_name,
        )


def _log_mt_experiment_to_langfuse(
    langfuse_handle, scores: dict, eval_run_name
) -> None:
    """Log multi-turn evaluation scores to Langfuse.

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
                name=f"ragas_mt_{metric_name}",
                value=float(value),
                comment=f"Eval run: {run_name}",
            )
        client.flush()
        logger.info("Langfuse multi-turn experiment run logged: %s", run_name)
    except Exception as exc:
        logger.warning("Failed to log multi-turn scores to Langfuse: %s", exc)


def _log_mt_per_turn_scores(
    langfuse_handle,
    metric_name: str,
    entries: list[tuple[str | None, float | None]],
) -> None:
    """Attach one Langfuse score per turn on its own per-turn trace.

    ``entries`` is a list of ``(trace_id, value)`` pairs — one per scored turn.
    Missing trace ids or values are skipped.
    """
    if langfuse_handle is None:
        return
    client = langfuse_handle["client"]
    try:
        for trace_id, value in entries:
            if not trace_id or value is None:
                continue
            try:
                fvalue = float(value)
            except (TypeError, ValueError):
                continue
            client.create_score(
                trace_id=trace_id,
                name=f"ragas_mt_turn_{metric_name}",
                value=fvalue,
            )
        client.flush()
    except Exception as exc:
        logger.warning("Failed to log per-turn scores to Langfuse: %s", exc)


def _log_mt_per_conversation_scores(
    langfuse_handle,
    metric_name: str,
    entries: list[tuple[str | None, float | None]],
) -> None:
    """Attach one Langfuse score per conversation to its last turn's trace.

    ``entries`` is a list of ``(last_turn_trace_id, value)`` pairs — one per
    replayed conversation. Uses ``ragas_mt_{metric_name}`` naming (same as the
    aggregated run-level score) so both the per-conversation and aggregate
    scores share a name and are comparable in the Langfuse UI.
    """
    if langfuse_handle is None:
        return
    client = langfuse_handle["client"]
    try:
        for trace_id, value in entries:
            if not trace_id or value is None:
                continue
            try:
                fvalue = float(value)
            except (TypeError, ValueError):
                continue
            client.create_score(
                trace_id=trace_id,
                name=f"ragas_mt_{metric_name}",
                value=fvalue,
            )
        client.flush()
    except Exception as exc:
        logger.warning("Failed to log per-conversation scores to Langfuse: %s", exc)


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


@pytest.mark.evaluation
class TestMultiTurnQuality:
    """Multi-turn quality gate tests against the seeded 'rag_eval' collection."""

    @pytest.fixture(scope="class")
    async def mt_responses(
        self,
        eval_assistant,
        mt_dataset,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Replay all multi-turn conversations once per test class.
        Returns a list of replayed conversation dicts.

        When ``EVAL_USE_CACHE=1`` is set and a cache file exists, conversation
        replay is skipped entirely — cached turn data (answers, contexts) is
        returned directly. On a cache miss the live replay runs and the result
        is saved for the next run.

        Conversations are replayed sequentially to maximize stability and
        isolation during evaluation.
        """
        from tests.evaluation.conftest import (
            _MT_CACHE_FILE,
            load_response_cache,
            replay_conversation,
            save_response_cache,
        )

        # ── Cache hit path ────────────────────────────────────────────────
        cached = load_response_cache(_MT_CACHE_FILE)
        if cached is not None:
            replayed = cached.get("conversations", [])
            assert len(replayed) >= 3, (
                f"Cached mt_responses has only {len(replayed)} conversations "
                "(minimum 3 required) — delete the cache file and re-run without EVAL_USE_CACHE"
            )
            if eval_csv_exporter:
                total_turns = sum(len(r["turns"]) for r in replayed)
                eval_csv_exporter.record_metadata(
                    dataset_multiturn_conversations=len(mt_dataset),
                    dataset_multiturn_sampled=min(len(mt_dataset), _MAX_CONVERSATIONS),
                    dataset_multiturn_replayed_ok=len(replayed),
                    dataset_multiturn_total_turns=total_turns,
                    multiturn_failed_turns=0,
                    multiturn_rag_llm_calls=0,  # 0 — loaded from cache
                )
            return replayed

        # ── Cache miss path — run live replay ────────────────────────────
        conversations = mt_dataset[:_MAX_CONVERSATIONS]

        total = len(conversations)
        t0 = time.monotonic()
        limit = asyncio.Semaphore(EVAL_CONCURRENCY)

        async def replay(conv):
            async with limit:
                result = await replay_conversation(
                    eval_assistant, conv, eval_run_name=eval_run_name
                )
            ok = sum(not t.get("error") for t in result["turns"])
            logger.info(
                "[mt_responses] %s: %d/%d turns OK",
                conv.get("conversation_id", "?"),
                ok,
                len(result["turns"]),
            )
            return result if ok else None

        logger.info("[mt_responses] Replaying %d conversations…", total)
        results = await asyncio.gather(*map(replay, conversations))
        replayed = [r for r in results if r]
        elapsed_total = time.monotonic() - t0
        logger.info(
            "[mt_responses] Done: %d/%d successful in %.0fs",
            len(replayed),
            total,
            elapsed_total,
        )

        assert len(replayed) >= 3, (
            f"Only {len(replayed)} conversations replayed successfully "
            "(minimum 3 required) — check eval_assistant and mt_dataset"
        )

        if eval_csv_exporter:
            total_turns = sum(len(r["turns"]) for r in replayed)
            failed_turns = sum(
                sum(1 for t in r["turns"] if t.get("error")) for r in replayed
            )
            eval_csv_exporter.record_metadata(
                dataset_multiturn_conversations=len(mt_dataset),
                dataset_multiturn_sampled=len(conversations),
                dataset_multiturn_replayed_ok=len(replayed),
                dataset_multiturn_total_turns=total_turns,
                multiturn_failed_turns=failed_turns,
                multiturn_rag_llm_calls=total_turns * 2,
            )

        save_response_cache(_MT_CACHE_FILE, {"conversations": replayed})
        return replayed

    # -------------------------------------------------------------------
    # Conversation-level metrics
    # -------------------------------------------------------------------

    async def test_topic_adherence(
        self,
        mt_responses,
        eval_ragas_llm,
        eval_langfuse_client,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Topic Adherence: does the system address the topics raised across all turns?
        Uses Ragas TopicAdherence with reference_topics from the dataset.
        """
        from ragas.metrics import TopicAdherenceScore

        from tests.evaluation.conftest import build_ragas_multiturn_sample

        metric = TopicAdherenceScore(llm=eval_ragas_llm)

        async def _score_one(replayed):
            sample = build_ragas_multiturn_sample(replayed)
            if not sample.user_input or not sample.reference_topics:
                return None
            logger.info(
                "Scoring TopicAdherence for conversation %s (%d turns)",
                replayed.get("conversation_id", "?"),
                len(sample.user_input) // 2,
            )
            result = await metric.multi_turn_ascore(sample)
            score = float(result)
            valid_turns = [
                t
                for t in replayed.get("turns", [])
                if not t.get("error") and t.get("trace_id")
            ]
            last_trace_id = valid_turns[-1]["trace_id"] if valid_turns else None
            return (
                score,
                last_trace_id,
                replayed.get("conversation_id", ""),
                replayed.get("pattern_type", ""),
            )

        scored = await _score_all(mt_responses, _score_one, "TopicAdherence")
        scores = [s for s, *_ in scored]
        per_conv_entries = [(tid, s) for s, tid, *_ in scored]

        assert scores, "No TopicAdherence scores collected"
        mean_score = sum(scores) / len(scores)
        logger.info(
            "Topic Adherence: %.3f (threshold=%.2f)",
            mean_score,
            _TOPIC_ADHERENCE_THRESHOLD,
        )
        _log_mt_score_distribution("Topic Adherence", scores)
        _log_mt_per_conversation_scores(
            eval_langfuse_client, "topic_adherence", per_conv_entries
        )
        _log_mt_experiment_to_langfuse(
            eval_langfuse_client, {"topic_adherence": mean_score}, eval_run_name
        )
        if eval_csv_exporter:
            for s, tid, conv_id, pattern in scored:
                eval_csv_exporter.record_multiturn_conv_score(
                    conv_id, pattern, "topic_adherence", s, tid
                )
            n_expected = len(mt_responses)
            eval_csv_exporter.record_summary(
                "multiturn",
                "topic_adherence",
                mean_score,
                _TOPIC_ADHERENCE_THRESHOLD,
                expected_llm_calls=n_expected,
                actual_traces=len(scored),
                scoring_errors=n_expected - len(scored),
            )

        assert mean_score >= _TOPIC_ADHERENCE_THRESHOLD, (
            f"Topic adherence {mean_score:.3f} is below threshold "
            f"{_TOPIC_ADHERENCE_THRESHOLD}. The assistant may be going off-topic "
            "in multi-turn conversations."
        )

    async def test_conversation_quality(
        self,
        mt_responses,
        eval_ragas_llm,
        eval_langfuse_client,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Conversation Quality: combined goal accuracy + coherence check.

        Uses a single AspectCritic that evaluates whether the conversation
        achieves the user's information goal AND maintains coherence across
        turns. Merging the two formerly separate checks (goal_accuracy and
        conversation_coherence) into one avoids 15 redundant LLM calls while
        retaining the same quality signal — both previous metrics scored at
        ceiling (1.0) with binary AspectCritic, so a combined definition
        provides equivalent discriminating power.

        """
        from ragas.metrics import AspectCritic

        from tests.evaluation.conftest import build_ragas_multiturn_sample

        metric = AspectCritic(
            name="conversation_quality",
            definition=(
                "Evaluate two aspects of this multi-turn conversation:\n"
                "The reference states the user's goal and the expected final answer.\n"
                "1) GOAL ACHIEVEMENT: By the end of the conversation, the AI "
                "assistant has provided information that fully addresses the "
                "user's information goal. The cumulative answers across turns "
                "cover the key facts the user was seeking.\n"
                "2) COHERENCE: The assistant's responses are non-contradictory "
                "and demonstrate awareness of information shared in previous "
                "turns. The assistant builds on prior context rather than "
                "repeating itself or contradicting earlier statements.\n"
                "Both aspects must be satisfied for a positive score."
            ),
            llm=eval_ragas_llm,
        )

        async def _score_one(replayed):
            sample = build_ragas_multiturn_sample(replayed)
            if len(sample.user_input) < 4:  # Need at least 2 turns
                return None
            logger.info(
                "Scoring ConversationQuality for conversation %s (%d turns)",
                replayed.get("conversation_id", "?"),
                len(sample.user_input) // 2,
            )
            result = await metric.multi_turn_ascore(sample)
            score = float(result)
            valid_turns = [
                t
                for t in replayed.get("turns", [])
                if not t.get("error") and t.get("trace_id")
            ]
            last_trace_id = valid_turns[-1]["trace_id"] if valid_turns else None
            return (
                score,
                last_trace_id,
                replayed.get("conversation_id", ""),
                replayed.get("pattern_type", ""),
            )

        scored = await _score_all(mt_responses, _score_one, "ConversationQuality")
        scores = [s for s, *_ in scored]
        per_conv_entries = [(tid, s) for s, tid, *_ in scored]

        assert scores, "No ConversationQuality scores collected"
        mean_score = sum(scores) / len(scores)
        logger.info(
            "Conversation Quality: %.3f (threshold=%.2f)",
            mean_score,
            _CONVERSATION_QUALITY_THRESHOLD,
        )
        _log_mt_score_distribution("Conversation Quality", scores)
        _log_mt_per_conversation_scores(
            eval_langfuse_client, "conversation_quality", per_conv_entries
        )
        _log_mt_experiment_to_langfuse(
            eval_langfuse_client, {"conversation_quality": mean_score}, eval_run_name
        )
        if eval_csv_exporter:
            for s, tid, conv_id, pattern in scored:
                eval_csv_exporter.record_multiturn_conv_score(
                    conv_id, pattern, "conversation_quality", s, tid
                )
            n_expected = len(mt_responses)
            eval_csv_exporter.record_summary(
                "multiturn",
                "conversation_quality",
                mean_score,
                _CONVERSATION_QUALITY_THRESHOLD,
                expected_llm_calls=n_expected,
                actual_traces=len(scored),
                scoring_errors=n_expected - len(scored),
            )

        assert mean_score >= _CONVERSATION_QUALITY_THRESHOLD, (
            f"Conversation quality {mean_score:.3f} is below threshold "
            f"{_CONVERSATION_QUALITY_THRESHOLD}. The assistant may not be "
            "fulfilling the user's goals or may be contradicting itself "
            "across conversation turns."
        )

    async def test_routing_accuracy(self, mt_responses, eval_csv_exporter):
        """Turns that need documents search; rewording requests do not.

        No extra model calls. Answering from memory a turn that needed documents
        is the serious error, so it has no tolerance at all.
        """
        turns = [t for r in mt_responses for t in r["turns"] if t.get("route")]
        assert turns, "No routes recorded; delete the response cache"
        wrong = [
            t for t in turns if (t["route"] == "retrieve") != t["expected_retrieval"]
        ]
        for t in wrong:
            logger.warning("Routed to %s: %s", t["route"], t["user_message"])
        # Few turns skip the search, so always searching must not score well.
        by_kind = {
            kind: [t not in wrong for t in turns if t["expected_retrieval"] is kind]
            for kind in (True, False)
        }
        rates = {k: sum(v) / len(v) for k, v in by_kind.items() if v}
        accuracy = sum(rates.values()) / len(rates)
        logger.info("Routing accuracy: %.3f, by kind %s", accuracy, rates)
        if eval_csv_exporter:
            eval_csv_exporter.record_summary(
                "multiturn", "routing_accuracy", accuracy, _ROUTING_ACCURACY_THRESHOLD
            )
        ungrounded = [
            t["user_message"] for t in turns if t["route"] in ("casual", "blocked")
        ]
        assert not ungrounded, f"Answered without documents: {ungrounded}"
        assert accuracy >= _ROUTING_ACCURACY_THRESHOLD

    # -------------------------------------------------------------------
    # Per-turn decomposed metrics
    # -------------------------------------------------------------------

    @pytest.fixture(scope="class")
    async def mt_turn_faithfulness(self, mt_responses, eval_ragas_llm):
        """
        Score per-turn faithfulness once for the whole class.

        Both test_per_turn_faithfulness and test_retrieval_degradation need
        faithfulness scores per turn. Running them sequentially here (via
        _score_all) maximizes stability.

        Returns a list of dicts with keys:
            score, turn_number, trace_id, conv_id, user_message, answer
        """
        from ragas.dataset_schema import SingleTurnSample
        from ragas.metrics import Faithfulness

        faithfulness_metric = Faithfulness(llm=eval_ragas_llm)

        turn_items = []
        for replayed in mt_responses:
            for turn in replayed["turns"]:
                if turn.get("error") or not turn.get("answer"):
                    continue
                if not turn.get("contexts"):
                    continue
                turn_items.append(
                    {
                        "replayed_conv_id": replayed.get("conversation_id", ""),
                        **turn,
                    }
                )

        async def _score_turn(item):
            if "conversation_history" not in item:
                logger.warning(
                    "Turn %d of %s has no conversation_history key — "
                    "cache may be stale; delete it and re-run for accurate faithfulness scores",
                    item.get("turn_number", 0),
                    item["replayed_conv_id"],
                )
            all_contexts = item["contexts"] + item.get("conversation_history", [])
            sample = SingleTurnSample(
                user_input=item["user_message"],
                response=item["answer"],
                retrieved_contexts=all_contexts if all_contexts else [""],
                reference=item.get("reference_answer", ""),
            )
            logger.info(
                "Scoring Faithfulness for conversation %s, turn %d",
                item["replayed_conv_id"],
                item.get("turn_number", 0),
            )
            score = await faithfulness_metric.single_turn_ascore(sample)
            return {
                "score": float(score),
                "turn_number": item.get("turn_number", 0),
                "trace_id": item.get("trace_id"),
                "conv_id": item["replayed_conv_id"],
                "user_message": item["user_message"],
                "answer": item["answer"],
            }

        return await _score_all(turn_items, _score_turn, "TurnFaithfulness")

    async def test_per_turn_faithfulness(
        self,
        mt_turn_faithfulness,
        eval_langfuse_client,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Per-turn Faithfulness: is each turn's answer grounded in its retrieved context?
        Decomposes conversations into single-turn samples and averages.

        Reuses mt_turn_faithfulness fixture — no extra LLM calls.
        """
        scored = mt_turn_faithfulness

        if len(scored) < 3:
            pytest.skip(
                f"Only {len(scored)} turns with retrieved contexts — "
                "need at least 3 for a meaningful faithfulness score"
            )

        scores = [s["score"] for s in scored]
        mean_score = sum(scores) / len(scores)

        _log_mt_per_turn_scores(
            eval_langfuse_client,
            "faithfulness",
            [(s["trace_id"], s["score"]) for s in scored],
        )
        logger.info(
            "Per-turn Faithfulness: %.3f (threshold=%.2f)",
            mean_score,
            _TURN_FAITHFULNESS_THRESHOLD,
        )
        _log_mt_experiment_to_langfuse(
            eval_langfuse_client, {"turn_faithfulness": mean_score}, eval_run_name
        )
        if eval_csv_exporter:
            for s in scored:
                eval_csv_exporter.record_multiturn_turn_score(
                    s["conv_id"],
                    s["turn_number"],
                    s["user_message"],
                    s["answer"],
                    "turn_faithfulness",
                    s["score"],
                    s["trace_id"],
                )
            eval_csv_exporter.record_summary(
                "multiturn",
                "turn_faithfulness",
                mean_score,
                _TURN_FAITHFULNESS_THRESHOLD,
                expected_llm_calls=len(scored),
                actual_traces=len(scored),
            )

        assert mean_score >= _TURN_FAITHFULNESS_THRESHOLD, (
            f"Per-turn faithfulness {mean_score:.3f} is below threshold "
            f"{_TURN_FAITHFULNESS_THRESHOLD}. The assistant may be hallucinating "
            "in multi-turn context."
        )

    async def test_per_turn_answer_relevancy(
        self,
        mt_responses,
        eval_ragas_llm,
        eval_ragas_embeddings,
        eval_langfuse_client,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Per-turn Answer Relevancy: does each turn's answer address its question?

        Uses single_turn_ascore() sequentially (same pattern as mt_turn_faithfulness)
        instead of the synchronous evaluate() + Dataset batch call. The batch
        approach triggered a nested-asyncio deadlock: evaluate() calls
        Executor.results() which calls asyncio.run() via nest_asyncio, blocking
        the outer pytest-asyncio event loop's I/O pump.
        """
        from ragas.dataset_schema import SingleTurnSample
        from ragas.metrics import AnswerRelevancy

        metric = AnswerRelevancy(
            llm=eval_ragas_llm,
            embeddings=eval_ragas_embeddings,
        )

        turn_items = []
        for replayed in mt_responses:
            for turn in replayed["turns"]:
                if turn.get("error") or not turn.get("answer"):
                    continue
                turn_items.append(
                    {
                        "replayed_conv_id": replayed.get("conversation_id", ""),
                        **turn,
                    }
                )

        if len(turn_items) < 3:
            pytest.skip(
                f"Only {len(turn_items)} turns available for relevancy evaluation — "
                "need at least 3 for a meaningful score"
            )

        async def _score_turn(item):
            sample = SingleTurnSample(
                user_input=item["user_message"],
                response=item["answer"],
                retrieved_contexts=item.get("contexts") or [""],
                reference=item.get("reference_answer", ""),
            )
            logger.info(
                "Scoring AnswerRelevancy for conversation %s, turn %d",
                item["replayed_conv_id"],
                item.get("turn_number", 0),
            )
            score = await metric.single_turn_ascore(sample)
            return {
                "score": float(score),
                "turn_number": item.get("turn_number", 0),
                "trace_id": item.get("trace_id"),
                "conv_id": item["replayed_conv_id"],
                "user_message": item["user_message"],
                "answer": item["answer"],
            }

        scored = await _score_all(turn_items, _score_turn, "TurnAnswerRelevancy")

        if len(scored) < 3:
            pytest.skip(
                f"Only {len(scored)} turns scored successfully — "
                "need at least 3 for a meaningful relevancy score"
            )

        scores = [s["score"] for s in scored]
        mean_score = sum(scores) / len(scores)

        _log_mt_per_turn_scores(
            eval_langfuse_client,
            "answer_relevancy",
            [(s["trace_id"], s["score"]) for s in scored],
        )
        logger.info(
            "Per-turn Answer Relevancy: %.3f (threshold=%.2f)",
            mean_score,
            _TURN_RELEVANCY_THRESHOLD,
        )
        _log_mt_experiment_to_langfuse(
            eval_langfuse_client, {"turn_answer_relevancy": mean_score}, eval_run_name
        )
        if eval_csv_exporter:
            for s in scored:
                eval_csv_exporter.record_multiturn_turn_score(
                    s["conv_id"],
                    s["turn_number"],
                    s["user_message"],
                    s["answer"],
                    "turn_answer_relevancy",
                    s["score"],
                    s["trace_id"],
                )
            eval_csv_exporter.record_summary(
                "multiturn",
                "turn_answer_relevancy",
                mean_score,
                _TURN_RELEVANCY_THRESHOLD,
                expected_llm_calls=len(turn_items),
                actual_traces=len(scored),
                scoring_errors=len(turn_items) - len(scored),
            )

        assert mean_score >= _TURN_RELEVANCY_THRESHOLD, (
            f"Per-turn answer relevancy {mean_score:.3f} is below threshold "
            f"{_TURN_RELEVANCY_THRESHOLD}. The assistant may not be addressing "
            "the user's questions in multi-turn context."
        )

    async def test_retrieval_degradation(
        self,
        mt_turn_faithfulness,
        eval_langfuse_client,
        eval_csv_exporter,
        eval_run_name,
    ):
        """
        Retrieval Degradation: does quality drop significantly as the conversation progresses?
        Compares the mean faithfulness of the first turn with that of the last ones.
        Threshold: degradation (delta) <= 0.15

        Reuses mt_turn_faithfulness fixture — no extra LLM calls.
        """
        scored = mt_turn_faithfulness

        # Group turns by position
        turn_scores: dict[int, list[float]] = defaultdict(list)
        degradation_entries: list[tuple[str | None, float]] = []
        for s in scored:
            turn_scores[s["turn_number"]].append(s["score"])
            degradation_entries.append((s["trace_id"], s["score"]))

        _log_mt_per_turn_scores(
            eval_langfuse_client, "faithfulness_degradation", degradation_entries
        )

        if not turn_scores:
            pytest.skip("No turns with contexts available for degradation analysis")

        sorted_positions = sorted(turn_scores.keys())
        if len(sorted_positions) < 2:
            pytest.skip("Need at least 2 turn positions for degradation analysis")

        first_pos = sorted_positions[0]
        first_mean = sum(turn_scores[first_pos]) / len(turn_scores[first_pos])
        # Few conversations reach the last turn, and one score would decide.
        last_scores: list[float] = []
        last_pos = first_pos
        for pos in reversed(sorted_positions[1:]):
            last_pos = pos
            last_scores += turn_scores[pos]
            if len(last_scores) >= _MIN_LAST_TURNS:
                break
        last_mean = sum(last_scores) / len(last_scores)
        degradation = first_mean - last_mean

        logger.info(
            "Retrieval Degradation: turn-%d mean=%.3f, turns from %d mean=%.3f, "
            "delta=%.3f (max=%.2f)",
            first_pos,
            first_mean,
            last_pos,
            last_mean,
            degradation,
            _MAX_RETRIEVAL_DEGRADATION,
        )

        # Log per-position means
        for pos in sorted_positions:
            pos_mean = sum(turn_scores[pos]) / len(turn_scores[pos])
            logger.info(
                "  Turn %d: mean faithfulness=%.3f (n=%d)",
                pos,
                pos_mean,
                len(turn_scores[pos]),
            )

        _log_mt_experiment_to_langfuse(
            eval_langfuse_client,
            {
                "retrieval_degradation": degradation,
                "turn_1_faithfulness": first_mean,
                f"turn_{last_pos}_faithfulness": last_mean,
            },
            eval_run_name,
        )
        if eval_csv_exporter:
            eval_csv_exporter.record_summary(
                "multiturn",
                "retrieval_degradation",
                degradation,
                _MAX_RETRIEVAL_DEGRADATION,
                ceiling=True,
                expected_llm_calls=0,
                actual_traces=len(scored),
            )

        assert degradation <= _MAX_RETRIEVAL_DEGRADATION, (
            f"Retrieval degradation {degradation:.3f} exceeds maximum "
            f"{_MAX_RETRIEVAL_DEGRADATION}. Quality drops significantly from "
            f"turn {first_pos} ({first_mean:.3f}) to turns from {last_pos} "
            f"({last_mean:.3f}). Check context management in multi-turn flows."
        )
