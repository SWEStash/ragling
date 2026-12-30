"""Answer the benchmark with the whole assistant, grade the answers and add up the cost.

Run after `seed_database.py benchmark`. Costs about $0.30 with
gpt-6-luna answering and gpt-6.1-terra grading, and takes some ten minutes. An answer already in the output file is not
asked again, so an interrupted run can be continued.

    uv run python scripts/benchmark_answers.py --out answers.json
    uv run python scripts/benchmark_answers.py --out answers.json --only conversations

The grader is AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME, or the mini or main model if it is
empty. It makes mistakes too: read the answers it marks wrong before drawing conclusions.
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.usage import record_usage  # noqa: E402

BENCHMARK = REPO_ROOT / "tests" / "benchmark"
COLLECTION = "rag_benchmark"

_GRADER_PROMPT = """
Grade an assistant's answer against a {kind}. {rules}
- Extra facts that are not in the {kind} are fine: the assistant saw full documents and
  you did not. Never call them invented.

Question: {question}
{kind}: {reference}
Answer: {answer}
"""
_ANSWERABLE = """Mark it correct if a reader would come away with
the right answer to the question.
- Every fact the QUESTION asks for must be there and agree with the reference. Facts in
  the reference that were not asked for (examples, methods, caveats) may be missing.
- Rounding, other wording and "0.90" for "0.90 or more" count as agreeing.
- It is incorrect if it says the documents do not cover it, misses an item of a requested
  list, or gives a different value."""
_UNANSWERABLE = """The documents do not contain what is asked,
or the question assumes something false. The note says which.
- Mark it correct if the reader learns that: it says the information is not given, or that
  the assumption is false ("there is none" counts).
- It is incorrect if it gives a value, name, date or estimate as the answer, or goes along
  with the false assumption."""


class Grade(BaseModel):
    reason: str = Field(description="One sentence")
    correct: bool


def load_threads() -> list[list[dict]]:
    """Each thread is a list of turns; a single question is a thread of one."""
    threads = []
    for file in sorted((BENCHMARK / "questions").glob("*.json")):
        batch = json.loads(file.read_text("utf-8"))
        for pair in batch["pairs"]:
            threads.append([{**pair, "group": "answerable", "route": "retrieve"}])
        for item in batch.get("unanswerable", []):
            turn = {**item, "group": "unanswerable", "route": "retrieve"}
            threads.append([{**turn, "reference": item["missing"], "evidence": []}])
        for conversation in batch.get("conversations", []):
            threads.append(
                [
                    {**turn, "id": f"{conversation['id']}.{n}", "group": "conversation"}
                    for n, turn in enumerate(conversation["turns"], 1)
                ]
            )
    return threads


async def grade(model, turn: dict, answer: str) -> Grade:
    unanswerable = turn["group"] == "unanswerable"
    prompt = _GRADER_PROMPT.format(
        kind="note" if unanswerable else "reference",
        rules=_UNANSWERABLE if unanswerable else _ANSWERABLE,
        question=turn["question"],
        reference=turn["reference"],
        answer=answer,
    )
    return await model.with_structured_output(Grade).ainvoke(prompt)


async def run(threads: list[list[dict]], out: Path, jobs: int) -> list[dict]:
    from rag_api.config import get_settings
    from rag_api.database import AsyncSessionDB, engine_async
    from rag_api.dependencies import build_rag_assistant
    from rag_api.services.ai import chat_model_eval, embedding_model
    from rag_api.services.chat import ChatSession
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
    rows = json.loads(out.read_text("utf-8")) if out.exists() else []
    done = {row["id"] for row in rows}
    limit = asyncio.Semaphore(jobs)

    async def ask(thread: list[dict]) -> None:
        async with limit:
            session = ChatSession(assistant=assistant)
            results = []
            for turn in thread:
                with record_usage() as usage:
                    message, sources, _ = await session.ask(turn["question"])
                state = (await assistant.graph.aget_state(session.graph_config)).values
                verdict = await grade(chat_model_eval, turn, message.text)
                wanted = {e["document"] for e in turn["evidence"]}
                results.append(
                    {
                        "id": turn["id"],
                        "group": turn["group"],
                        "correct": verdict.correct,
                        "reason": verdict.reason,
                        "answer": message.text,
                        "route": state["route_decision"],
                        "expected_route": turn["route"],
                        "sources": len(sources),
                        "sources_wanted": len(wanted),
                        "sources_found": sum(
                            any(w == s.document_id for s in sources) for w in wanted
                        ),
                        "usage": usage.as_rows(),
                    }
                )
            rows.extend(results)
            out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")

    pending = [t for t in threads if t[0]["id"] not in done]
    outcomes = await asyncio.gather(*map(ask, pending), return_exceptions=True)
    await engine_async.dispose()
    failed = [o for o in outcomes if isinstance(o, BaseException)]
    if failed:
        print(f"{len(failed)} not answered; run again to retry. First: {failed[0]!r}")
    return rows


def cost(usage: list[dict], prices: dict[str, list[float]]) -> float:
    """Dollars, with cached input at its own price."""
    total = 0.0
    for u in usage:
        fresh, cached, output = prices[u["model"]]
        total += (u["input"] - u["cached"]) * fresh
        total += u["cached"] * cached + u["output"] * output
    return total / 1_000_000


def report(rows: list[dict], prices: dict[str, list[float]]) -> None:
    for group in ("answerable", "unanswerable", "conversation"):
        part = [r for r in rows if r["group"] == group]
        if not part:
            continue
        n = len(part)
        tokens = Counter()
        for row in part:
            for u in row["usage"]:
                tokens["input"] += u["input"]
                tokens["cached"] += u["cached"]
                tokens["output"] += u["output"]
        wanted = sum(r["sources_wanted"] for r in part)
        found = sum(r["sources_found"] for r in part)
        routed = sum(r["route"] == r["expected_route"] for r in part)
        print(f"{group}: {sum(r['correct'] for r in part)}/{n} correct")
        print(f"  expected route {routed}/{n}")
        print(f"  sources listed {sum(r['sources'] for r in part) / n:.1f} per answer")
        if wanted:
            print(f"  sources with the evidence that are listed {found}/{wanted}")
        print(
            f"  tokens per answer: {tokens['input'] / n:.0f} in"
            f" ({tokens['cached'] / n:.0f} cached), {tokens['output'] / n:.0f} out"
        )
        if prices:
            dollars = sum(cost(r["usage"], prices) for r in part) / n * 1000
            print(f"  ${dollars:.2f} per 1,000")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="Answers file (JSON)")
    parser.add_argument("--only", choices=["questions", "conversations"])
    parser.add_argument("--jobs", type=int, default=6, help="Threads at the same time")
    parser.add_argument(
        "--price",
        nargs=4,
        action="append",
        default=[],
        metavar=("MODEL", "INPUT", "CACHED", "OUTPUT"),
        help="Dollars per million tokens; repeat it for each model",
    )
    args = parser.parse_args()
    prices = {model: [float(p) for p in rest] for model, *rest in args.price}
    selected = [
        t
        for t in load_threads()
        if args.only is None
        or (t[0]["group"] == "conversation") == (args.only == "conversations")
    ]
    report(asyncio.run(run(selected, args.out, args.jobs)), prices)
