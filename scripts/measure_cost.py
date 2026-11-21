"""Measure what indexing and answering cost with your models.

Run after `make seed-eval-db`. Holds a short conversation per sample topic, plus two
greetings, and reports tokens by step. Give your provider's prices, in dollars per
million tokens, to get money too:

    uv run python scripts/measure_cost.py --general 0.15 0.60 --embedding 0.02
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.usage import record_usage  # noqa: E402

QUESTIONS = REPO_ROOT / "tests" / "samples" / "questions.json"
MANIFEST = REPO_ROOT / "tests" / "fixtures" / "eval_db_manifest.json"
REWORD = {"en": "Can you say that more simply?", "es": "¿Puedes decirlo más simple?"}
SPANISH = {"gradient_descent", "transfer_learning"}


def cost(rows: list[dict], prices: dict[str, tuple[float, float]]) -> float | None:
    """Dollars for these rows, or None if a model has no price. Ignores cache discounts."""
    if any(row["model"] not in prices for row in rows):
        return None
    return (
        sum(
            row["input"] * prices[row["model"]][0]
            + row["output"] * prices[row["model"]][1]
            for row in rows
        )
        / 1_000_000
    )


def _show(title: str, rows: list[dict], per: int, prices, extra: str = "") -> dict:
    print(f"\n{title}{extra}")
    for row in rows:
        print(
            f"  {row['step']:<18}{row['model']:<24}"
            f"{row['calls'] / per:>6.1f} calls{row['input'] / per:>9.0f} in"
            f"{row['output'] / per:>7.0f} out"
        )
    total = cost(rows, prices)
    if total is not None:
        print(f"  ${1000 * total / per:.3f} per 1,000")
    return {"title": title, "count": per, "rows": rows, "cost": total}


async def _ask_all(assistant) -> dict[str, tuple[list, list[dict], list[str]]]:
    from rag_api.services.chat import ChatSession

    async def ask(session, message, kind):
        started = time.perf_counter()
        with record_usage() as usage:
            await session.ask(message)
        state = await assistant.graph.aget_state(session.graph_config)
        results[kind].append(
            (time.perf_counter() - started, usage, state.values["route_decision"])
        )

    results = {"New question": [], "Rewording": [], "Next question": [], "Greeting": []}
    topics = json.loads(QUESTIONS.read_text(encoding="utf-8"))["per_topic_questions"]
    for topic in topics:
        session = ChatSession(assistant=assistant)
        lang = "es" if topic["topic"] in SPANISH else "en"
        await ask(session, topic["rag_questions"][0]["question"], "New question")
        await ask(session, REWORD[lang], "Rewording")
        await ask(session, topic["rag_questions"][1]["question"], "Next question")
    for greeting in ("Hello!", "Muchas gracias"):
        await ask(ChatSession(assistant=assistant), greeting, "Greeting")
    return results


def _merge(recorders) -> list[dict]:
    total = recorders[0]
    for other in recorders[1:]:
        for key, count in other.totals.items():
            total.totals[key].update(count)
    return total.as_rows()


async def main(args) -> None:
    from sqlalchemy import text

    from rag_api.config import get_settings
    from rag_api.database import AsyncSessionDB, engine_async
    from rag_api.dependencies import build_rag_assistant
    from rag_api.services.ai import embedding_model
    from rag_api.services.indexing import _tokenizer
    from rag_api.services.vector_store import open_vector_store

    settings = get_settings()
    general = settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME
    nano = (
        settings.AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME
        or settings.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME
        or general
    )
    prices = {}
    if args.nano:
        prices[nano] = tuple(args.nano)
    if args.general:
        prices[general] = tuple(args.general)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    collection = "rag_eval"
    report = []

    async with AsyncSessionDB() as session:
        chunks = (
            await session.scalars(text(f"SELECT content FROM {collection}"))
        ).all()
    tokens = sum(len(_tokenizer.encode(c, disallowed_special=())) for c in chunks)
    documents = len(manifest["sources"])
    report.append(_show("Indexing, per document", manifest["usage"], documents, prices))
    print(f"  embeddings: {len(chunks)} chunks, about {tokens} tokens in total")
    if args.embedding is not None:
        print(f"  ${1000 * tokens * args.embedding / documents / 1e6:.3f} per 1,000")

    store = await open_vector_store(
        engine_async,
        embedding_model,
        collection,
        settings.AI_SERVICE_EMBEDDING_DIMENSIONS,
    )
    assistant = build_rag_assistant(
        vector_store=store, db_session_factory=AsyncSessionDB
    )
    for kind, answers in (await _ask_all(assistant)).items():
        seconds = statistics.median(a[0] for a in answers)
        routes = ", ".join(
            f"{n} {r}" for r, n in Counter(a[2] for a in answers).most_common()
        )
        report.append(
            _show(
                kind,
                _merge([a[1] for a in answers]),
                len(answers),
                prices,
                f" ({len(answers)} messages, median {seconds:.1f} s, route: {routes})",
            )
        )
    if args.output:
        args.output.write_text(
            json.dumps({"embedding_tokens": tokens, "steps": report}, indent=2) + "\n"
        )
    await engine_async.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    pair = {"nargs": 2, "type": float, "metavar": ("INPUT", "OUTPUT")}
    parser.add_argument("--general", **pair, help="Prices of the main model")
    parser.add_argument(
        "--nano", **pair, help="Prices of the small model, if different"
    )
    parser.add_argument("--embedding", type=float, help="Price of the embedding model")
    parser.add_argument("--output", type=Path, help="Also write the numbers as JSON")
    asyncio.run(main(parser.parse_args()))
