"""Check the benchmark in tests/benchmark. Free: no model is called."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[1] / "tests" / "benchmark"
PAIR_KINDS = {
    "paraphrase",
    "identifier",
    "version",
    "sibling",
    "multi_hop",
    "aggregate",
    "cross_language",
}
MIN_DOCUMENTS = {"multi_hop": 2, "aggregate": 3}
UNANSWERABLE_KINDS = {"near_miss", "false_premise"}
ROUTES = {"retrieve", "sufficient", "casual"}
SPLITS = {"tune", "held_out"}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def check(folder: Path = BENCHMARK) -> tuple[list[str], dict[str, Counter]]:
    """Return the errors found, and counts by kind."""
    texts = {
        path.stem: _normalize(path.read_text(encoding="utf-8"))
        for path in sorted((folder / "documents").glob("*.md"))
    }
    files = sorted((folder / "questions").glob("*.json"))
    data = [(f.stem, json.loads(f.read_text(encoding="utf-8"))) for f in files]
    errors: list[str] = []
    counts = {name: Counter() for name in ("documents", "pairs", "unanswerable")}
    counts["conversations"] = Counter()
    ids, questions, described = Counter(), Counter(), {}

    def known(where: str, names: list[str]) -> None:
        errors.extend(f"{where}: no document {n!r}" for n in names if n not in texts)

    def evidence(where: str, item: dict) -> set[str]:
        known(where, [e["document"] for e in item["evidence"]])
        for e in item["evidence"]:
            quote = _normalize(e["quote"])
            if not 30 <= len(quote) <= 400:
                errors.append(f"{where}: quote of {len(quote)} characters")
            if quote not in texts.get(e["document"], ""):
                errors.append(f"{where}: not in {e['document']}: {quote[:70]!r}")
        return {e["document"] for e in item["evidence"]}

    for _, batch in data:
        for doc in batch.get("documents", []):
            if doc["id"] in described:
                errors.append(f"{doc['id']}: described twice")
            described[doc["id"]] = doc
            counts["documents"][doc["language"]] += 1

    for name, batch in data:
        for pair in batch.get("pairs", []):
            where = pair["id"]
            ids[where] += 1
            questions[pair["question"]] += 1
            counts["pairs"][pair["kind"]] += 1
            if pair["kind"] not in PAIR_KINDS:
                errors.append(f"{where}: unknown kind {pair['kind']!r}")
            if pair["split"] not in SPLITS:
                errors.append(f"{where}: unknown split {pair['split']!r}")
            if not pair["question"].strip() or not pair["reference"].strip():
                errors.append(f"{where}: empty text")
            used = evidence(where, pair)
            if len(used) < MIN_DOCUMENTS.get(pair["kind"], 1):
                errors.append(f"{where}: {pair['kind']} needs more documents")
            known(where, pair["distractors"])
            if used & set(pair["distractors"]):
                errors.append(f"{where}: evidence is also a distractor")
        for item in batch.get("unanswerable", []):
            ids[item["id"]] += 1
            questions[item["question"]] += 1
            counts["unanswerable"][item["kind"]] += 1
            if item["kind"] not in UNANSWERABLE_KINDS or not item["missing"].strip():
                errors.append(f"{item['id']}: unknown kind, or 'missing' is empty")
            if item["split"] not in SPLITS:
                errors.append(f"{item['id']}: unknown split {item['split']!r}")
            known(item["id"], item["near"])
        for conversation in batch.get("conversations", []):
            ids[conversation["id"]] += 1
            counts["conversations"][name] += 1
            for number, turn in enumerate(conversation["turns"], 1):
                where = f"{conversation['id']} turn {number}"
                if turn["route"] not in ROUTES:
                    errors.append(f"{where}: unknown route {turn['route']!r}")
                if turn["route"] == "retrieve" and not turn["evidence"]:
                    errors.append(f"{where}: no evidence")
                evidence(where, turn)

    errors += [f"{i}: repeated id" for i, n in ids.items() if n > 1]
    errors += [f"repeated question: {q!r}" for q, n in questions.items() if n > 1]
    errors += [f"{i}: not described" for i in texts.keys() - described.keys()]
    errors += [f"{i}: file missing" for i in described.keys() - texts.keys()]
    for doc in described.values():
        if doc.get("supersedes"):
            known(doc["id"], [doc["supersedes"]])
    return errors, counts


def main() -> int:
    errors, counts = check()
    for name, counter in counts.items():
        print(f"{name}: {counter.total()} {dict(counter)}")
    print(f"{len(errors)} errors")
    print(*(f"  {e}" for e in errors), sep="\n", end="\n" if errors else "")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
