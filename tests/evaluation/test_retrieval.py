"""Does search find the right document? Needs embeddings, but no scoring model.

Run after `make seed-eval-db`.
"""

import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.evaluation

_QUESTIONS = Path(__file__).parents[1] / "samples" / "questions.json"

# Queries whose answer is in the document's metadata, not in its text.
_METADATA_CASES = [
    ("author", "What did José Núñez Example write?", "en", "transfer_learning"),
    ("author without accents", "Jose Nunez Example", "es", "transfer_learning"),
    ("author", "Papers by Example Author Eleven", "en", "bias_variance"),
    ("tag", "Documents about tabular data preprocessing", "en", "feature_engineering"),
    ("tag", "modelos preentrenados y ajuste fino", "es", "transfer_learning"),
    ("year", "What was published in 2021 about deployment?", "en", "mlops_lifecycle"),
]


def _load_questions() -> list[tuple[str, str, str]]:
    from tests.samples.content import gradient_descent, transfer_learning

    spanish = {gradient_descent.TOPIC, transfer_learning.TOPIC}
    data = json.loads(_QUESTIONS.read_text(encoding="utf-8"))
    return [
        (q["question"], "es" if t["topic"] in spanish else "en", t["topic"])
        for t in data["per_topic_questions"]
        for q in t["bm25_questions"] + t["rag_questions"]
    ]


async def _search_documents(assistant, query: str, lang: str) -> list:
    """The fused results, best first, as the graph would rank them."""
    dense = await assistant.vector_store.asimilarity_search_with_relevance_scores(
        query, k=assistant.retrieval_k, score_threshold=assistant.score_threshold
    )
    sparse = await assistant._bm25_search(query, k=assistant.retrieval_k, lang=lang)
    fused = assistant._rrf_fusion(dense, sparse, top_k=assistant.final_k)
    return [doc for doc, _ in fused]


async def _search(assistant, query: str, lang: str) -> list[str]:
    documents = await _search_documents(assistant, query, lang)
    return [d.metadata["document_id"].rpartition("_")[0] for d in documents]


def _phrases(text: str, size: int = 4) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


@pytest.mark.parametrize(("kind", "query", "lang", "topic"), _METADATA_CASES)
async def test_metadata_query_finds_document(eval_assistant, kind, query, lang, topic):
    assert topic in await _search(eval_assistant, query, lang), kind


async def test_sample_questions_find_their_document(eval_assistant):
    questions = _load_questions()
    missed, first = [], 0
    for query, lang, topic in questions:
        topics = await _search(eval_assistant, query, lang)
        first += topics[:1] == [topic]
        if topic not in topics:
            missed.append(query)
    print(
        f"\nfound {len(questions) - len(missed)}/{len(questions)}, "
        f"ranked first {first}/{len(questions)}"
    )
    assert len(missed) <= len(questions) * 0.05, missed


async def test_evidence_for_answers_is_retrieved(eval_assistant, eval_dataset):
    """Are the passages each reference answer relies on among the results?

    Compares phrases, because parsing a file changes its spacing and symbols.
    """
    missed, total = [], 0
    for pair in eval_dataset:
        lang = "es" if re.search(r"[¿áéíóúñ]", pair["question"]) else "en"
        documents = await _search_documents(eval_assistant, pair["question"], lang)
        found = set().union(*(_phrases(d.page_content) for d in documents), set())
        for quote in pair["reference_contexts"]:
            total += 1
            wanted = _phrases(quote)
            if len(wanted & found) < 0.7 * len(wanted):
                missed.append((pair["question"], quote[:80]))
    print(f"\nevidence found: {total - len(missed)}/{total}")
    print(*missed, sep="\n")
    assert len(missed) <= total * 0.1
