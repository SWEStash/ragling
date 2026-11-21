"""Check the evaluation datasets of the sample corpus. Free: no model is called."""

import importlib
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

FIXTURES = REPO_ROOT / "tests" / "fixtures"
TYPES = {"single_hop", "multi_hop"}
PATTERNS = {
    "progressive_deepening",
    "topic_drift_callback",
    "coreference_chain",
    "correction_clarification",
    "comparative",
}


def _load_corpus() -> dict[str, str]:
    names = (REPO_ROOT / "tests" / "samples" / "content").glob("[a-z]*.py")
    modules = [
        importlib.import_module(f"tests.samples.content.{n.stem}") for n in names
    ]
    return {m.TOPIC: _normalize(m.MEDIUM) for m in modules}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _check_quotes(where: str, item: dict, topics: list, corpus: dict) -> list[str]:
    errors = [f"{where}: unknown topic {t!r}" for t in topics if t not in corpus]
    texts = [corpus[t] for t in topics if t in corpus]
    quotes = item["reference_contexts"]
    if not quotes:
        errors.append(f"{where}: no reference_contexts")
    for quote in quotes:
        if len(quote) < 30 or not any(_normalize(quote) in t for t in texts):
            errors.append(f"{where}: not a quote from its topics: {quote[:70]!r}")
    for text in texts:
        if not any(_normalize(q) in text for q in quotes):
            errors.append(f"{where}: a listed topic is never quoted")
    return errors


def check_single(data: dict, corpus: dict) -> list[str]:
    errors, seen = [], set()
    for i, pair in enumerate(data["pairs"], 1):
        where, meta = f"pair {i}", pair["metadata"]
        if pair["question"] in seen or not pair["question"].strip():
            errors.append(f"{where}: empty or repeated question")
        seen.add(pair["question"])
        if not pair["reference"].strip():
            errors.append(f"{where}: empty reference")
        if meta["type"] not in TYPES:
            errors.append(f"{where}: unknown type {meta['type']!r}")
        if (meta["type"] == "multi_hop") != (len(pair["reference_contexts"]) > 1):
            errors.append(f"{where}: multi_hop means more than one quote")
        errors += _check_quotes(where, pair, meta["topics"], corpus)
    return errors


def check_multiturn(data: dict, corpus: dict) -> list[str]:
    errors = []
    for conv in data["conversations"]:
        name = conv["conversation_id"]
        if conv["pattern_type"] not in PATTERNS:
            errors.append(f"{name}: unknown pattern {conv['pattern_type']!r}")
        if not conv["conversation_goal"].strip():
            errors.append(f"{name}: no goal")
        used = {t for turn in conv["turns"] for t in turn["reference_topics"]}
        if set(conv["reference_topics"]) != used:
            errors.append(f"{name}: reference_topics differ from its turns")
        for number, turn in enumerate(conv["turns"], 1):
            where = f"{name} turn {number}"
            if turn["turn_number"] != number:
                errors.append(f"{where}: wrong turn_number")
            if any(n >= number for n in turn["requires_context_from"] or []):
                errors.append(f"{where}: depends on a later turn")
            if not turn["user_message"].strip() or not turn["reference_answer"].strip():
                errors.append(f"{where}: empty text")
            errors += _check_quotes(where, turn, turn["reference_topics"], corpus)
    return errors


def check_unanswerable(data: dict, corpus: dict) -> list[str]:
    errors, seen = [], set()
    for i, item in enumerate(data["questions"], 1):
        meta = item["metadata"]
        if item["question"] in seen or not item["missing"].strip():
            errors.append(f"question {i}: repeated, or 'missing' is empty")
        seen.add(item["question"])
        if meta["kind"] not in {"near_miss", "false_premise", "off_topic"}:
            errors.append(f"question {i}: unknown kind {meta['kind']!r}")
        if bool(meta["topics"]) == (meta["kind"] == "off_topic"):
            errors.append(f"question {i}: topics do not fit its kind")
        if not set(meta["topics"]) <= set(corpus):
            errors.append(f"question {i}: unknown topic")
    return errors


def main(folder: Path = FIXTURES) -> int:
    corpus, failed = _load_corpus(), False
    for name, check, key in (
        ("eval_dataset_silver.json", check_single, "pairs"),
        ("eval_multiturn_dataset.json", check_multiturn, "conversations"),
        ("eval_unanswerable_dataset.json", check_unanswerable, "questions"),
    ):
        if not (folder / name).exists():
            print(f"{name}: not found")
            failed = True
            continue
        data = json.loads((folder / name).read_text(encoding="utf-8"))
        errors = check(data, corpus)
        failed = failed or bool(errors)
        print(f"{name}: {len(data[key])} {key}, {len(errors)} errors")
        print(*(f"  {e}" for e in errors), sep="\n", end="\n" if errors else "")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*(Path(p) for p in sys.argv[1:2])))
