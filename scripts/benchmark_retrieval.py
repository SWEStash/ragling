"""Measure search on the benchmark: how much evidence it finds, and how much text it sends.

Run after `seed_database.py benchmark`. Embeds each question once (well under a cent)
and calls no chat model. Questions go to search as written, without the router.

    uv run python scripts/benchmark_retrieval.py
    uv run python scripts/benchmark_retrieval.py --split held_out --save results.json
"""

import argparse
import asyncio
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

BENCHMARK = REPO_ROOT / "tests" / "benchmark"
COLLECTION = "rag_benchmark"
FINAL_K = (4, 6, 8, 10, 12, 16)


def load_pairs() -> list[dict]:
    files = sorted((BENCHMARK / "questions").glob("*.json"))
    return [p for f in files for p in json.loads(f.read_text("utf-8"))["pairs"]]


def _phrases(text: str, size: int = 4) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def score(pair: dict, chunks: list[dict]) -> tuple[int, int]:
    """(quotes found, quotes wanted). A quote counts only in its own document."""
    found = defaultdict(set)
    for chunk in chunks:
        found[chunk["document"]] |= _phrases(chunk["text"])
    wanted = [(e["document"], _phrases(e["quote"])) for e in pair["evidence"]]
    hits = sum(len(q & found[doc]) >= 0.7 * len(q) for doc, q in wanted)
    return hits, len(wanted)


async def search(pairs: list[dict], jobs: int = 4) -> list[dict]:
    """The candidates of both searches for every question, best first."""
    from rag_api.config import get_settings
    from rag_api.database import AsyncSessionDB, engine_async
    from rag_api.dependencies import build_rag_assistant
    from rag_api.services.ai import embedding_model
    from rag_api.services.indexing import _tokenizer
    from rag_api.services.vector_store import open_vector_store

    settings = get_settings()
    store = await open_vector_store(
        engine_async,
        embedding_model,
        COLLECTION,
        settings.AI_SERVICE_EMBEDDING_DIMENSIONS,
    )
    assistant = build_rag_assistant(
        vector_store=store, db_session_factory=AsyncSessionDB
    )
    limit = asyncio.Semaphore(jobs)

    def describe(result) -> dict:
        doc, value = result
        return {
            "id": doc.id,
            "document": doc.metadata["document_id"],
            "text": doc.page_content,
            "tokens": len(_tokenizer.encode(doc.page_content, disallowed_special=())),
            "score": float(value),
        }

    async def one(pair: dict) -> dict:
        lang = "es" if pair["kind"] == "cross_language" else "en"
        async with limit:
            dense = await store.asimilarity_search_with_relevance_scores(
                pair["question"], k=assistant.retrieval_k * 2
            )
            sparse = await assistant._bm25_search(
                pair["question"], k=assistant.retrieval_k * 2, lang=lang
            )
        return {
            "pair": pair,
            "dense": [describe(r) for r in dense],
            "sparse": [describe(r) for r in sparse],
        }

    results = await asyncio.gather(*(one(p) for p in pairs))
    await engine_async.dispose()
    return results


def fuse(result: dict, k: int, threshold: float) -> list[dict]:
    """Reciprocal rank fusion, as the assistant does it."""
    dense = [c for c in result["dense"] if c["score"] >= threshold][:k]
    points, chunks = defaultdict(float), {}
    for ranking in (dense, result["sparse"][:k]):
        for rank, chunk in enumerate(ranking):
            chunks[chunk["id"]] = chunk
            points[chunk["id"]] += 1 / (61 + rank)
    return [chunks[i] for i in sorted(points, key=points.__getitem__, reverse=True)]


def summarize(rows: list[tuple[dict, list[dict]]]) -> dict:
    scores = [score(pair, chunks) for pair, chunks in rows]
    return {
        "questions": len(rows),
        "complete": sum(hits == wanted for hits, wanted in scores) / len(rows),
        "evidence": sum(h for h, _ in scores) / sum(w for _, w in scores),
        "tokens": sum(c["tokens"] for _, chunks in rows for c in chunks) / len(rows),
    }


def main(args) -> None:
    from rag_api.config import get_settings

    settings = get_settings()
    pairs = [p for p in load_pairs() if args.split in ("all", p["split"])]
    results = asyncio.run(search(pairs))
    if args.save:
        args.save.write_text(json.dumps(results, ensure_ascii=False), "utf-8")
    ranked = [
        (r["pair"], fuse(r, settings.RAG_RETRIEVAL_K, settings.RAG_THRESHOLD_SCORE))
        for r in results
    ]
    print(f"{'chunks':>8}{'complete':>10}{'evidence':>10}{'tokens':>8}")
    for k in sorted({*FINAL_K, settings.RAG_FINAL_K}):
        s = summarize([(pair, chunks[:k]) for pair, chunks in ranked])
        print(
            f"{k:>8}{s['complete']:>10.1%}{s['evidence']:>10.1%}{s['tokens']:>8.0f}"
            + ("  <- current setting" if k == settings.RAG_FINAL_K else "")
        )
    print(f"\nBy kind of question, with {settings.RAG_FINAL_K} chunks")
    for kind in sorted({p["kind"] for p in pairs}):
        rows = [(p, c[: settings.RAG_FINAL_K]) for p, c in ranked if p["kind"] == kind]
        s = summarize(rows)
        print(
            f"  {kind:<16}{s['questions']:>4} questions{s['complete']:>8.0%} complete"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="all", choices=["all", "tune", "held_out"])
    parser.add_argument("--save", type=Path, help="Write the candidates found (JSON)")
    main(parser.parse_args())
