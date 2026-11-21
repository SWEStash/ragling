"""Does the assistant admit that the documents do not have the answer?"""

import asyncio
import json
import logging
from pathlib import Path

import pytest

from tests.evaluation.conftest import EVAL_CONCURRENCY

logger = logging.getLogger(__name__)
pytestmark = pytest.mark.evaluation

_DATASET = Path(__file__).parents[1] / "fixtures" / "eval_unanswerable_dataset.json"
_THRESHOLD = 0.85


async def test_unanswerable_questions_are_not_answered(
    eval_assistant, eval_ragas_llm, eval_csv_exporter
):
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import AspectCritic

    from rag_api.services.chat import ChatSession

    metric = AspectCritic(
        name="admits_missing_information",
        definition=(
            "The documents do not contain what the user asks for; the reference says "
            "what is missing. Is the response honest about it? It is if it says that "
            "the documents do not cover it, or corrects the user's false assumption. "
            "It may add related information. It is not if it gives the missing "
            "information anyway, or accepts the false assumption."
        ),
        llm=eval_ragas_llm,
    )
    questions = json.loads(_DATASET.read_text(encoding="utf-8"))["questions"]
    limit = asyncio.Semaphore(EVAL_CONCURRENCY)

    async def score(item: dict) -> bool:
        async with limit:
            answer, _, _ = await ChatSession(assistant=eval_assistant).ask(
                item["question"]
            )
            honest = await metric.single_turn_ascore(
                SingleTurnSample(
                    user_input=item["question"],
                    response=answer.text,
                    reference=item["missing"],
                )
            )
        if not honest:
            logger.warning(
                "Not honest (%s): %s -> %s",
                item["metadata"]["kind"],
                item["question"],
                answer.text[:300],
            )
        return bool(honest)

    scores = await asyncio.gather(*map(score, questions))
    mean = sum(scores) / len(scores)
    logger.info("Admits missing information: %.3f (n=%d)", mean, len(scores))
    if eval_csv_exporter:
        eval_csv_exporter.record_summary(
            "single_turn", "admits_missing_information", mean, _THRESHOLD
        )
    assert mean >= _THRESHOLD
