"""Check the content modules, questions.json and the generated files.

    uv run python tests/samples/_verify.py
"""

from __future__ import annotations

import html
import importlib
import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tests.samples.content import SHARED_TERMS  # noqa: E402

SIZES = ("small", "medium", "large")
FORMATS = {
    "embeddings": "pdf",
    "model_evaluation": "docx",
    "neural_architectures": "pptx",
    "feature_engineering": "xlsx",
    "gradient_descent": "html",
    "transfer_learning": "txt",
    "mlops_lifecycle": "md",
    "bias_variance": "png",
    "ensemble_methods": "zip",
}
_MARKDOWN = [f"MARKDOWN_{s.upper()}" for s in SIZES]
SPECIAL_ATTRS = {
    "feature_engineering": ["TABLES"],
    "gradient_descent": ["HTML_TEMPLATE"],
    "mlops_lifecycle": _MARKDOWN,
    "bias_variance": _MARKDOWN,
    "ensemble_methods": _MARKDOWN,
}


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _all_text(mod) -> str:
    """Every string a module can put into a file, lowercased."""
    parts = [mod.TITLE, mod.LARGE, str(getattr(mod, "TABLES", ""))]
    parts += [getattr(mod, attr, "") for attr in _MARKDOWN]
    return _normalize(" ".join(parts)).lower()


def _extract(path: Path) -> str | None:
    """Extract text from a generated file (None for images)."""
    ext = path.suffix[1:]
    if ext in ("txt", "md"):
        return path.read_text(encoding="utf-8")
    if ext == "html":
        raw = re.sub(r"<style>.*?</style>", " ", path.read_text("utf-8"), flags=re.S)
        return html.unescape(re.sub(r"<[^>]+>", " ", raw))
    if ext == "zip":
        with zipfile.ZipFile(path) as zf:
            return "\n".join(zf.read(n).decode("utf-8") for n in zf.namelist())
    if ext == "docx":
        from docx import Document

        return "\n".join(p.text for p in Document(str(path)).paragraphs)
    if ext == "pptx":
        from pptx import Presentation

        return "\n".join(
            shape.text_frame.text
            for slide in Presentation(str(path)).slides
            for shape in slide.shapes
            if shape.has_text_frame
        )
    if ext == "xlsx":
        from openpyxl import load_workbook

        return "\n".join(
            str(value)
            for ws in load_workbook(path)
            for row in ws.iter_rows(values_only=True)
            for value in row
            if value is not None
        )
    if ext == "pdf":
        import pypdfium2

        pdf = pypdfium2.PdfDocument(str(path))
        return "\n".join(page.get_textpage().get_text_range() for page in pdf)
    if ext == "png":
        from PIL import Image

        with Image.open(path) as img:
            img.load()
        return None
    raise ValueError(f"Unexpected format: {path.name}")


def check_module(topic: str, mod) -> list[str]:
    errors = []
    if mod.TOPIC != topic:
        errors.append(f"TOPIC is {mod.TOPIC!r}")
    if len(mod.BM25_ANCHOR_PHRASES) != 5:
        errors.append("expected 5 anchor phrases")
    errors += [
        f"anchor not in MEDIUM: {p!r}"
        for p in mod.BM25_ANCHOR_PHRASES
        if p not in mod.MEDIUM
    ]
    errors += [
        f"missing attribute {a}"
        for a in SPECIAL_ATTRS.get(topic, [])
        if not hasattr(mod, a)
    ]
    for key in ("authors", "tags", "published_at"):
        if not mod.METADATA.get(key):
            errors.append(f"METADATA has no {key}")
    return errors


def check_files(topic: str, mod) -> list[str]:
    errors = []
    for size in SIZES:
        path = HERE / "generated" / f"{topic}_{size}.{FORMATS[topic]}"
        if not path.exists():
            errors.append(f"missing file {path.name}")
            continue
        extracted = _extract(path)
        if extracted is None:
            continue
        extracted = _normalize(extracted)
        for block in getattr(mod, size.upper()).split("\n\n"):
            block = _normalize(block.lstrip("#"))
            if block not in extracted:
                errors.append(f"{path.name} lacks: {block[:60]!r}")
    return errors


def check_shared_terms(corpus: dict[str, str], modules: dict) -> list[str]:
    errors = []
    for term in SHARED_TERMS.values():
        phrase = term["phrase"]
        found = {t for t, text in corpus.items() if phrase.lower() in text}
        if found != set(term["topics"]):
            errors.append(f"{phrase!r}: expected {term['topics']}, found {found}")
        errors += [
            f"{phrase!r} not in {t}.MEDIUM"
            for t in term["topics"]
            if phrase not in modules[t].MEDIUM
        ]
    return errors


def check_questions(modules: dict) -> list[str]:
    data = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    errors = []
    ids: list[str] = []
    for entry in data["per_topic_questions"]:
        topic = entry["topic"]
        bm25, rag = entry["bm25_questions"], entry["rag_questions"]
        ids += [q["id"] for q in bm25 + rag]
        if (len(bm25), len(rag)) != (5, 5):
            errors.append(f"{topic}: expected 5 BM25 and 5 RAG questions")
        if [q["anchor_phrase"] for q in bm25] != modules[topic].BM25_ANCHOR_PHRASES:
            errors.append(f"{topic}: anchor phrases differ from the module")
        errors += [
            f"{topic}: no such file {name}"
            for name in entry["files"].values()
            if not (HERE / name).exists()
        ]
    cross = data["cross_topic_questions"]
    ids += [q["id"] for q in cross]
    expected = {t["cross_question"]: t["topics"] for t in SHARED_TERMS.values()}
    if {q["id"]: q["expected_sources"] for q in cross} != expected:
        errors.append("cross-topic questions differ from SHARED_TERMS")
    if len(ids) != 100 or len(set(ids)) != 100:
        errors.append(f"expected 100 unique ids, got {len(set(ids))} of {len(ids)}")
    return errors


def main() -> int:
    modules = {
        t: importlib.import_module(f"tests.samples.content.{t}") for t in FORMATS
    }
    corpus = {t: _all_text(m) for t, m in modules.items()}

    results = {
        t: check_module(t, m) + check_files(t, m) for t, m in modules.items()
    }
    results["shared terms"] = check_shared_terms(corpus, modules)
    results["questions.json"] = check_questions(modules)

    for name, errors in results.items():
        print(f"{name}: {'FAIL' if errors else 'OK'}")
        for error in errors:
            print(f"  - {error}")

    failed = any(results.values())
    print("\nSOME FAILURES, see above" if failed else "\nALL OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
