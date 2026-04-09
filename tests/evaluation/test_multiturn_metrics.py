"""
Multi-turn conversation quality gate tests for the RAG pipeline.

These tests measure conversation-level quality (topic adherence, goal accuracy,
coherence, tool call accuracy) and per-turn decomposed quality (faithfulness,
relevancy, retrieval degradation) against the multi-turn eval dataset, using
the "rag_eval" database collection seeded by scripts/seed_eval_database.py.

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

import logging
from collections import defaultdict
from datetime import datetime, timezone

import pytest

from tests.evaluation.conftest import aggregate_score

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.evaluation


# ---------------------------------------------------------------------------
# Conversation-level thresholds
# ---------------------------------------------------------------------------

_TOPIC_ADHERENCE_THRESHOLD = 0.60
_GOAL_ACCURACY_THRESHOLD = 0.55
_COHERENCE_THRESHOLD = 0.60
_TOOL_CALL_ACCURACY_THRESHOLD = 0.55

# ---------------------------------------------------------------------------
# Per-turn decomposed thresholds
# ---------------------------------------------------------------------------

_TURN_FAITHFULNESS_THRESHOLD = 0.65
_TURN_RELEVANCY_THRESHOLD = 0.60
_MAX_RETRIEVAL_DEGRADATION = 0.15

# ---------------------------------------------------------------------------
# Custom LLM-as-judge thresholds
# ---------------------------------------------------------------------------

_CONTEXT_CARRYOVER_THRESHOLD = 0.55
_COREFERENCE_RESOLUTION_THRESHOLD = 0.50

# Warning threshold for individual conversations
_CRITICAL_FLOOR = 0.25

# Maximum conversations to replay (cost control)
_MAX_CONVERSATIONS = 15


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
    langfuse_handle,
    scores: dict,
    run_name: str,
) -> None:
    """Log multi-turn evaluation scores to Langfuse.

    Scores are attached to both the real run-level trace and the run session,
    so they're discoverable from the run trace drill-down and from the
    Sessions view.
    """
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
    async def mt_responses(self, eval_assistant, mt_dataset, eval_langfuse_client):
        """
        Replay all multi-turn conversations once per test class.
        Returns a list of replayed conversation dicts.
        """
        from tests.evaluation.conftest import replay_conversation

        conversations = mt_dataset[:_MAX_CONVERSATIONS]
        replayed = []
        eval_run_name = (
            eval_langfuse_client["run_name"] if eval_langfuse_client else None
        )

        for conv in conversations:
            conv_id = conv.get("conversation_id", "?")
            logger.info(
                "Replaying conversation %s (%s, %d turns)...",
                conv_id,
                conv.get("pattern_type", "?"),
                len(conv.get("turns", [])),
            )
            try:
                result = await replay_conversation(
                    eval_assistant, conv, eval_run_name=eval_run_name
                )
                successful_turns = [t for t in result["turns"] if not t.get("error")]
                if successful_turns:
                    replayed.append(result)
                    logger.info(
                        "  %s: %d/%d turns successful",
                        conv_id,
                        len(successful_turns),
                        len(result["turns"]),
                    )
                else:
                    logger.warning("  %s: all turns failed", conv_id)
            except Exception as exc:
                logger.warning("  %s: replay failed — %s", conv_id, exc)

        assert len(replayed) >= 3, (
            f"Only {len(replayed)} conversations replayed successfully "
            "(minimum 3 required) — check eval_assistant and mt_dataset"
        )
        return replayed

    # -------------------------------------------------------------------
    # Conversation-level metrics (Phase 3)
    # -------------------------------------------------------------------

    async def test_topic_adherence(
        self, mt_responses, eval_ragas_llm, eval_langfuse_client
    ):
        """
        Topic Adherence: does the system address the topics raised across all turns?
        Uses Ragas TopicAdherence with reference_topics from the dataset.
        Threshold: mean >= 0.60
        """
        from ragas.metrics import TopicAdherenceScore

        from tests.evaluation.conftest import build_ragas_multiturn_sample

        metric = TopicAdherenceScore(llm=eval_ragas_llm)

        scores = []
        per_conv_entries: list[tuple[str | None, float | None]] = []
        for replayed in mt_responses:
            sample = build_ragas_multiturn_sample(replayed)
            if not sample.user_input or not sample.reference_topics:
                continue
            try:
                result = await metric.multi_turn_ascore(sample)
                score = float(result)
                scores.append(score)
                valid_turns = [
                    t for t in replayed.get("turns", [])
                    if not t.get("error") and t.get("trace_id")
                ]
                last_trace_id = valid_turns[-1]["trace_id"] if valid_turns else None
                per_conv_entries.append((last_trace_id, score))
            except Exception as exc:
                logger.warning(
                    "TopicAdherence failed for %s: %s",
                    replayed["conversation_id"],
                    exc,
                )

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
            eval_langfuse_client,
            {"topic_adherence": mean_score},
            run_name=f"mt-topic-adherence-{datetime.now(timezone.utc).date()}",
        )

        assert mean_score >= _TOPIC_ADHERENCE_THRESHOLD, (
            f"Topic adherence {mean_score:.3f} is below threshold "
            f"{_TOPIC_ADHERENCE_THRESHOLD}. The assistant may be going off-topic "
            "in multi-turn conversations."
        )

    async def test_goal_accuracy(
        self, mt_responses, eval_ragas_llm, eval_langfuse_client
    ):
        """
        Goal Accuracy: did the conversation achieve the user's information goal?
        Uses Ragas AspectCritic with a goal-achievement definition.
        AgentGoalAccuracyWithReference is designed for tool-calling agent benchmarks
        and requires ToolCall/ToolOutput messages — our samples only have
        HumanMessage/AIMessage pairs, so it scores 0 on every sample.
        Threshold: mean >= 0.55
        """
        from ragas.metrics import AspectCritic

        from tests.evaluation.conftest import build_ragas_multiturn_sample

        metric = AspectCritic(
            name="goal_accuracy",
            definition=(
                "By the end of the conversation, the AI assistant has provided "
                "information that fully addresses the user's information goal. "
                "The final response (or the cumulative answers across turns) covers "
                "the key facts the user was seeking. Incomplete, evasive, or "
                "off-topic final responses should lower the score."
            ),
            llm=eval_ragas_llm,
        )

        scores = []
        per_conv_entries: list[tuple[str | None, float | None]] = []
        for replayed in mt_responses:
            sample = build_ragas_multiturn_sample(replayed)
            if not sample.user_input:
                continue
            try:
                result = await metric.multi_turn_ascore(sample)
                score = float(result)
                scores.append(score)
                valid_turns = [
                    t for t in replayed.get("turns", [])
                    if not t.get("error") and t.get("trace_id")
                ]
                last_trace_id = valid_turns[-1]["trace_id"] if valid_turns else None
                per_conv_entries.append((last_trace_id, score))
            except Exception as exc:
                logger.warning(
                    "GoalAccuracy failed for %s: %s",
                    replayed["conversation_id"],
                    exc,
                )

        assert scores, "No GoalAccuracy scores collected"
        mean_score = sum(scores) / len(scores)
        logger.info(
            "Goal Accuracy: %.3f (threshold=%.2f)",
            mean_score,
            _GOAL_ACCURACY_THRESHOLD,
        )
        _log_mt_score_distribution("Goal Accuracy", scores)
        _log_mt_per_conversation_scores(
            eval_langfuse_client, "goal_accuracy", per_conv_entries
        )
        _log_mt_experiment_to_langfuse(
            eval_langfuse_client,
            {"goal_accuracy": mean_score},
            run_name=f"mt-goal-accuracy-{datetime.now(timezone.utc).date()}",
        )

        assert mean_score >= _GOAL_ACCURACY_THRESHOLD, (
            f"Goal accuracy {mean_score:.3f} is below threshold "
            f"{_GOAL_ACCURACY_THRESHOLD}. The assistant may not be fulfilling "
            "the user's information needs across conversation turns."
        )

    async def test_conversation_coherence(
        self, mt_responses, eval_ragas_llm, eval_langfuse_client
    ):
        """
        Conversation Coherence: are responses non-contradictory and building
        on prior context across turns?
        Uses Ragas AspectCritic with a custom multi-turn definition.
        Threshold: mean >= 0.60
        """
        from ragas.metrics import AspectCritic

        from tests.evaluation.conftest import build_ragas_multiturn_sample

        metric = AspectCritic(
            name="conversation_coherence",
            definition=(
                "The AI assistant's responses across all turns of the conversation "
                "are coherent, non-contradictory, and demonstrate awareness of "
                "information shared in previous turns. The assistant builds on "
                "prior context rather than repeating itself or contradicting "
                "earlier statements. Follow-up answers appropriately reference "
                "or extend information from earlier turns."
            ),
            llm=eval_ragas_llm,
        )

        scores = []
        per_conv_entries: list[tuple[str | None, float | None]] = []
        for replayed in mt_responses:
            sample = build_ragas_multiturn_sample(replayed)
            if len(sample.user_input) < 4:  # Need at least 2 turns
                continue
            try:
                score = await metric.multi_turn_ascore(sample)
                fval = float(score)
                scores.append(fval)
                valid_turns = [
                    t for t in replayed.get("turns", [])
                    if not t.get("error") and t.get("trace_id")
                ]
                last_trace_id = valid_turns[-1]["trace_id"] if valid_turns else None
                per_conv_entries.append((last_trace_id, fval))
            except Exception as exc:
                logger.warning(
                    "Coherence failed for %s: %s",
                    replayed["conversation_id"],
                    exc,
                )

        assert scores, "No Coherence scores collected"
        mean_score = sum(scores) / len(scores)
        logger.info(
            "Conversation Coherence: %.3f (threshold=%.2f)",
            mean_score,
            _COHERENCE_THRESHOLD,
        )
        _log_mt_score_distribution("Conversation Coherence", scores)
        _log_mt_per_conversation_scores(
            eval_langfuse_client, "conversation_coherence", per_conv_entries
        )
        _log_mt_experiment_to_langfuse(
            eval_langfuse_client,
            {"conversation_coherence": mean_score},
            run_name=f"mt-coherence-{datetime.now(timezone.utc).date()}",
        )

        assert mean_score >= _COHERENCE_THRESHOLD, (
            f"Conversation coherence {mean_score:.3f} is below threshold "
            f"{_COHERENCE_THRESHOLD}. The assistant may be contradicting itself "
            "or failing to build on prior conversation context."
        )

    async def test_tool_call_accuracy(
        self, mt_responses, eval_ragas_llm, eval_langfuse_client
    ):
        """
        Tool Call Accuracy: did the system correctly decide when to retrieve?
        Compares expected_retrieval flags from the dataset with actual behavior.
        Threshold: mean >= 0.55
        """
        # Compute accuracy based on whether retrieval happened when expected
        correct = 0
        total = 0

        for replayed in mt_responses:
            for turn in replayed["turns"]:
                if turn.get("error"):
                    continue
                total += 1
                expected = turn.get("expected_retrieval", True)
                actual = bool(turn.get("contexts"))
                if expected == actual:
                    correct += 1

        assert total > 0, "No turns available for tool call accuracy"
        score = correct / total
        logger.info(
            "Tool Call Accuracy: %.3f (threshold=%.2f, %d/%d correct)",
            score,
            _TOOL_CALL_ACCURACY_THRESHOLD,
            correct,
            total,
        )
        _log_mt_experiment_to_langfuse(
            eval_langfuse_client,
            {"tool_call_accuracy": score},
            run_name=f"mt-tool-accuracy-{datetime.now(timezone.utc).date()}",
        )

        assert score >= _TOOL_CALL_ACCURACY_THRESHOLD, (
            f"Tool call accuracy {score:.3f} is below threshold "
            f"{_TOOL_CALL_ACCURACY_THRESHOLD}. The assistant may be retrieving "
            "when it should reuse prior context, or vice versa."
        )

    # -------------------------------------------------------------------
    # Per-turn decomposed metrics (Phase 4)
    # -------------------------------------------------------------------

    async def test_per_turn_faithfulness(
        self, mt_responses, eval_ragas_llm, eval_langfuse_client
    ):
        """
        Per-turn Faithfulness: is each turn's answer grounded in its retrieved context?
        Decomposes conversations into single-turn samples and averages.
        Threshold: mean >= 0.65
        """
        from ragas import evaluate
        from ragas.metrics import faithfulness

        faithfulness_metric = faithfulness
        faithfulness_metric.llm = eval_ragas_llm

        questions, answers, contexts_list, ground_truths, turn_trace_ids = (
            [],
            [],
            [],
            [],
            [],
        )

        for replayed in mt_responses:
            for turn in replayed["turns"]:
                if turn.get("error") or not turn.get("answer"):
                    continue
                # Only score turns that have retrieved contexts
                if not turn.get("contexts"):
                    continue
                questions.append(turn["user_message"])
                answers.append(turn["answer"])
                contexts_list.append(turn["contexts"])
                ground_truths.append(turn.get("reference_answer", ""))
                turn_trace_ids.append(turn.get("trace_id"))

        assert len(questions) >= 5, (
            f"Only {len(questions)} turns with contexts available for "
            "faithfulness evaluation (minimum 5)"
        )

        from datasets import Dataset

        dataset = Dataset.from_dict(
            {
                "question": questions,
                "answer": answers,
                "contexts": contexts_list,
                "ground_truth": ground_truths,
            }
        )

        result = evaluate(dataset, metrics=[faithfulness_metric])
        per_row = result.to_pandas()["faithfulness"].tolist()
        _log_mt_per_turn_scores(
            eval_langfuse_client,
            "faithfulness",
            list(zip(turn_trace_ids, per_row)),
        )
        score = aggregate_score(result, "faithfulness")
        logger.info(
            "Per-turn Faithfulness: %.3f (threshold=%.2f)",
            score,
            _TURN_FAITHFULNESS_THRESHOLD,
        )

        _log_mt_experiment_to_langfuse(
            eval_langfuse_client,
            {"turn_faithfulness": score},
            run_name=f"mt-turn-faithfulness-{datetime.now(timezone.utc).date()}",
        )

        assert score >= _TURN_FAITHFULNESS_THRESHOLD, (
            f"Per-turn faithfulness {score:.3f} is below threshold "
            f"{_TURN_FAITHFULNESS_THRESHOLD}. The assistant may be hallucinating "
            "in multi-turn context."
        )

    async def test_per_turn_answer_relevancy(
        self,
        mt_responses,
        eval_ragas_llm,
        eval_ragas_embeddings,
        eval_langfuse_client,
    ):
        """
        Per-turn Answer Relevancy: does each turn's answer address its question?
        Threshold: mean >= 0.60
        """
        from ragas import evaluate
        from ragas.metrics import answer_relevancy

        answer_relevancy.llm = eval_ragas_llm
        answer_relevancy.embeddings = eval_ragas_embeddings

        questions, answers, contexts_list, ground_truths, turn_trace_ids = (
            [],
            [],
            [],
            [],
            [],
        )

        for replayed in mt_responses:
            for turn in replayed["turns"]:
                if turn.get("error") or not turn.get("answer"):
                    continue
                questions.append(turn["user_message"])
                answers.append(turn["answer"])
                contexts_list.append(turn.get("contexts") or [""])
                ground_truths.append(turn.get("reference_answer", ""))
                turn_trace_ids.append(turn.get("trace_id"))

        assert len(questions) >= 5, (
            f"Only {len(questions)} turns available for relevancy evaluation "
            "(minimum 5)"
        )

        from datasets import Dataset

        dataset = Dataset.from_dict(
            {
                "question": questions,
                "answer": answers,
                "contexts": contexts_list,
                "ground_truth": ground_truths,
            }
        )

        result = evaluate(dataset, metrics=[answer_relevancy])
        per_row = result.to_pandas()["answer_relevancy"].tolist()
        _log_mt_per_turn_scores(
            eval_langfuse_client,
            "answer_relevancy",
            list(zip(turn_trace_ids, per_row)),
        )
        score = aggregate_score(result, "answer_relevancy")
        logger.info(
            "Per-turn Answer Relevancy: %.3f (threshold=%.2f)",
            score,
            _TURN_RELEVANCY_THRESHOLD,
        )

        _log_mt_experiment_to_langfuse(
            eval_langfuse_client,
            {"turn_answer_relevancy": score},
            run_name=f"mt-turn-relevancy-{datetime.now(timezone.utc).date()}",
        )

        assert score >= _TURN_RELEVANCY_THRESHOLD, (
            f"Per-turn answer relevancy {score:.3f} is below threshold "
            f"{_TURN_RELEVANCY_THRESHOLD}. The assistant may not be addressing "
            "the user's questions in multi-turn context."
        )

    async def test_retrieval_degradation(
        self, mt_responses, eval_ragas_llm, eval_langfuse_client
    ):
        """
        Retrieval Degradation: does quality drop significantly as the conversation progresses?
        Compares mean faithfulness of turn-1 vs later turns.
        Threshold: degradation (delta) <= 0.15
        """
        from ragas.metrics import Faithfulness

        faithfulness_metric = Faithfulness(llm=eval_ragas_llm)

        # Group turns by position
        turn_scores: dict[int, list[float]] = defaultdict(list)
        degradation_entries: list[tuple[str | None, float]] = []

        for replayed in mt_responses:
            for turn in replayed["turns"]:
                if turn.get("error") or not turn.get("answer"):
                    continue
                if not turn.get("contexts"):
                    continue

                turn_num = turn.get("turn_number", 0)

                from ragas.dataset_schema import SingleTurnSample

                sample = SingleTurnSample(
                    user_input=turn["user_message"],
                    response=turn["answer"],
                    retrieved_contexts=turn["contexts"],
                    reference=turn.get("reference_answer", ""),
                )

                try:
                    score = await faithfulness_metric.single_turn_ascore(sample)
                    fval = float(score)
                    turn_scores[turn_num].append(fval)
                    degradation_entries.append((turn.get("trace_id"), fval))
                except Exception as exc:
                    logger.warning(
                        "Faithfulness scoring failed for turn %d: %s",
                        turn_num,
                        exc,
                    )

        _log_mt_per_turn_scores(
            eval_langfuse_client, "faithfulness_degradation", degradation_entries
        )

        if not turn_scores:
            pytest.skip("No turns with contexts available for degradation analysis")

        sorted_positions = sorted(turn_scores.keys())
        if len(sorted_positions) < 2:
            pytest.skip("Need at least 2 turn positions for degradation analysis")

        first_pos = sorted_positions[0]
        last_pos = sorted_positions[-1]
        first_mean = sum(turn_scores[first_pos]) / len(turn_scores[first_pos])
        last_mean = sum(turn_scores[last_pos]) / len(turn_scores[last_pos])
        degradation = first_mean - last_mean

        logger.info(
            "Retrieval Degradation: turn-%d mean=%.3f, turn-%d mean=%.3f, "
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
            run_name=f"mt-degradation-{datetime.now(timezone.utc).date()}",
        )

        assert degradation <= _MAX_RETRIEVAL_DEGRADATION, (
            f"Retrieval degradation {degradation:.3f} exceeds maximum "
            f"{_MAX_RETRIEVAL_DEGRADATION}. Quality drops significantly from "
            f"turn {first_pos} ({first_mean:.3f}) to turn {last_pos} "
            f"({last_mean:.3f}). Check context management in multi-turn flows."
        )

    # -------------------------------------------------------------------
    # Custom LLM-as-judge metrics (Phase 5)
    # -------------------------------------------------------------------

    async def test_context_carryover(
        self, mt_responses, eval_ragas_llm, eval_langfuse_client
    ):
        """
        Context Carryover: does the system leverage information from previous turns
        without unnecessary re-retrieval?
        Uses Ragas SimpleCriteriaScore with a multi-turn criteria definition.
        Threshold: mean >= 0.55
        """
        from ragas.metrics import SimpleCriteriaScore

        from tests.evaluation.conftest import build_ragas_multiturn_sample

        metric = SimpleCriteriaScore(
            name="context_carryover",
            definition=(
                "Evaluate whether the AI assistant effectively carries forward "
                "and builds upon information from previous conversation turns. "
                "The assistant should reference, integrate, or extend prior "
                "answers when relevant, rather than treating each turn in "
                "isolation. Unnecessary repetition of previously stated facts "
                "or failure to acknowledge prior context should lower the score."
            ),
            llm=eval_ragas_llm,
        )

        scores = []
        per_conv_entries: list[tuple[str | None, float | None]] = []
        for replayed in mt_responses:
            sample = build_ragas_multiturn_sample(replayed)
            if len(sample.user_input) < 4:  # Need at least 2 turns
                continue
            try:
                score = await metric.multi_turn_ascore(sample)
                fval = float(score)
                scores.append(fval)
                valid_turns = [
                    t for t in replayed.get("turns", [])
                    if not t.get("error") and t.get("trace_id")
                ]
                last_trace_id = valid_turns[-1]["trace_id"] if valid_turns else None
                per_conv_entries.append((last_trace_id, fval))
            except Exception as exc:
                logger.warning(
                    "Context Carryover failed for %s: %s",
                    replayed["conversation_id"],
                    exc,
                )

        assert scores, "No Context Carryover scores collected"
        mean_score = sum(scores) / len(scores)
        logger.info(
            "Context Carryover: %.3f (threshold=%.2f)",
            mean_score,
            _CONTEXT_CARRYOVER_THRESHOLD,
        )
        _log_mt_score_distribution("Context Carryover", scores)
        _log_mt_per_conversation_scores(
            eval_langfuse_client, "context_carryover", per_conv_entries
        )
        _log_mt_experiment_to_langfuse(
            eval_langfuse_client,
            {"context_carryover": mean_score},
            run_name=f"mt-context-carryover-{datetime.now(timezone.utc).date()}",
        )

        assert mean_score >= _CONTEXT_CARRYOVER_THRESHOLD, (
            f"Context carryover {mean_score:.3f} is below threshold "
            f"{_CONTEXT_CARRYOVER_THRESHOLD}. The assistant may not be leveraging "
            "information from previous turns effectively."
        )

    async def test_coreference_resolution(
        self, mt_responses, eval_ragas_llm, eval_langfuse_client
    ):
        """
        Coreference Resolution: does the system correctly resolve pronouns
        and implicit references to entities from earlier turns?
        Uses Ragas AspectCritic, filtered to conversations with coreference targets.
        Threshold: mean >= 0.50
        """
        from ragas.metrics import AspectCritic

        from tests.evaluation.conftest import build_ragas_multiturn_sample

        metric = AspectCritic(
            name="coreference_resolution",
            definition=(
                "The AI assistant correctly resolves all pronouns, "
                "demonstratives, and implicit references in the user's messages "
                "to the correct entities or concepts from earlier turns in the "
                "conversation. For example, if the user says 'how is it trained?' "
                "after asking about boosting, the assistant should understand "
                "'it' refers to boosting. Misresolution of references or "
                "confusion about what the user is referring to should lower "
                "the score."
            ),
            llm=eval_ragas_llm,
        )

        # Filter to conversations that have coreference targets
        coref_conversations = []
        for replayed in mt_responses:
            has_coref = any(
                t.get("coreference_targets") for t in replayed.get("turns", [])
            )
            # Also include coreference_chain pattern conversations
            if has_coref or replayed.get("pattern_type") == "coreference_chain":
                coref_conversations.append(replayed)

        if not coref_conversations:
            # Fall back to scoring all multi-turn conversations
            coref_conversations = [
                r for r in mt_responses if len(r.get("turns", [])) >= 2
            ]

        scores = []
        per_conv_entries: list[tuple[str | None, float | None]] = []
        for replayed in coref_conversations:
            sample = build_ragas_multiturn_sample(replayed)
            if len(sample.user_input) < 4:
                continue
            try:
                score = await metric.multi_turn_ascore(sample)
                fval = float(score)
                scores.append(fval)
                valid_turns = [
                    t for t in replayed.get("turns", [])
                    if not t.get("error") and t.get("trace_id")
                ]
                last_trace_id = valid_turns[-1]["trace_id"] if valid_turns else None
                per_conv_entries.append((last_trace_id, fval))
            except Exception as exc:
                logger.warning(
                    "Coreference Resolution failed for %s: %s",
                    replayed["conversation_id"],
                    exc,
                )

        assert scores, "No Coreference Resolution scores collected"
        mean_score = sum(scores) / len(scores)
        logger.info(
            "Coreference Resolution: %.3f (threshold=%.2f)",
            mean_score,
            _COREFERENCE_RESOLUTION_THRESHOLD,
        )
        _log_mt_score_distribution("Coreference Resolution", scores)
        _log_mt_per_conversation_scores(
            eval_langfuse_client, "coreference_resolution", per_conv_entries
        )
        _log_mt_experiment_to_langfuse(
            eval_langfuse_client,
            {"coreference_resolution": mean_score},
            run_name=f"mt-coreference-{datetime.now(timezone.utc).date()}",
        )

        assert mean_score >= _COREFERENCE_RESOLUTION_THRESHOLD, (
            f"Coreference resolution {mean_score:.3f} is below threshold "
            f"{_COREFERENCE_RESOLUTION_THRESHOLD}. The assistant may not be "
            "correctly resolving pronouns and implicit references across turns."
        )

    # -------------------------------------------------------------------
    # Informational breakdown
    # -------------------------------------------------------------------

    async def test_per_pattern_breakdown(
        self, mt_responses, eval_ragas_llm, eval_langfuse_client
    ):
        """
        Informational breakdown: compare conversation-level coherence scores
        across different conversation patterns.
        This test never fails — it logs results for observability.
        """
        from ragas.metrics import AspectCritic

        from tests.evaluation.conftest import build_ragas_multiturn_sample

        metric = AspectCritic(
            name="overall_quality",
            definition=(
                "The AI assistant provides helpful, accurate, and coherent "
                "responses throughout the entire conversation, correctly "
                "handling topic transitions, follow-up questions, and "
                "references to prior context."
            ),
            llm=eval_ragas_llm,
        )

        pattern_scores: dict[str, list[float]] = defaultdict(list)

        for replayed in mt_responses:
            sample = build_ragas_multiturn_sample(replayed)
            if len(sample.user_input) < 4:
                continue
            try:
                score = await metric.multi_turn_ascore(sample)
                pattern_scores[replayed["pattern_type"]].append(float(score))
            except Exception as exc:
                logger.warning(
                    "Pattern breakdown scoring failed for %s: %s",
                    replayed["conversation_id"],
                    exc,
                )

        logger.info("Per-pattern quality breakdown:")
        all_scores = {}
        for pattern, scores in sorted(pattern_scores.items()):
            mean = sum(scores) / len(scores) if scores else 0.0
            logger.info("  %-30s mean=%.3f (n=%d)", pattern, mean, len(scores))
            all_scores[f"pattern_{pattern}"] = mean

        if all_scores:
            _log_mt_experiment_to_langfuse(
                eval_langfuse_client,
                all_scores,
                run_name=f"mt-pattern-breakdown-{datetime.now(timezone.utc).date()}",
            )
