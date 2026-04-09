"""
Generate a synthetic evaluation dataset using Ragas TestsetGenerator.

One-time script that produces Q&A pairs from the sample corpus for RAG quality measurement.

Usage:
    make generate-eval-data
    # or directly:
    uv run python scripts/generate_eval_dataset.py

Prerequisites:
    - Real AI credentials configured in .env (AI_SERVICE_API_KEY must not be "test-key")

Output:
    tests/fixtures/eval_dataset_silver.json — commit this file to version-control
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Target language for generated questions/answers. Must match the source corpus
# language so the eval set realistically mirrors production traffic.
TARGET_LANGUAGE = "spanish"

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

_MANIFEST_PATH = REPO_ROOT / "tests" / "fixtures" / "eval_db_manifest.json"


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


def _load_manifest() -> dict:
    """Load the eval DB seed manifest or fail fast with a clear message."""
    if not _MANIFEST_PATH.exists():
        print(f"ERROR: Eval DB manifest not found at {_MANIFEST_PATH}")
        print("       Seed the eval DB first: make seed-eval-db")
        sys.exit(1)
    return json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))


def _parse_size_from_filename(filename: str) -> str | None:
    """Extract the size suffix (small|medium|large) from '<topic>_<size>.<ext>'."""
    stem = Path(filename).stem  # strip extension
    _, _, size = stem.rpartition("_")
    if size in {"small", "medium", "large"}:
        return size
    return None


def _load_corpus(manifest: dict):
    """
    Load the eval corpus from content modules, driven entirely by the seed manifest.

    For each source indexed into the eval DB, pick the content module text
    constant (SMALL/MEDIUM/LARGE) that matches the size suffix of the seeded
    filename. This guarantees the silver dataset is generated from the same
    size of content that the vector DB actually holds, eliminating drift.
    """
    from langchain_core.documents import Document

    docs = []
    for entry in manifest.get("sources", []):
        topic = entry.get("topic")
        filename = entry.get("file", "")
        size = _parse_size_from_filename(filename)
        if not topic or not size:
            print(f"  Skipping manifest entry (cannot parse size): {entry}")
            continue

        try:
            mod = importlib.import_module(f"tests.samples.content.{topic}")
        except ImportError as exc:
            print(f"  Skipping {topic}: content module not found ({exc})")
            continue

        text = getattr(mod, size.upper(), None)
        if not text or not isinstance(text, str):
            print(f"  Skipping {topic}: no {size.upper()} text on content module")
            continue

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "topic": topic,
                    "title": getattr(mod, "TITLE", topic),
                    "source_url": f"tests/samples/content/{topic}.py",
                    "size": size,
                    "seeded_file": filename,
                },
            )
        )
    return docs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    from rag_api.config import Settings

    settings = Settings()

    if not settings.AI_SERVICE_API_KEY or settings.AI_SERVICE_API_KEY == "test-key":
        print("ERROR: Real AI credentials required.")
        print("       Set AI_SERVICE_API_KEY (and related vars) in your .env file.")
        sys.exit(1)

    try:
        from ragas.run_config import RunConfig
        from ragas.testset import TestsetGenerator
        from ragas.testset.graph import KnowledgeGraph, Node, NodeType
        from ragas.testset.persona import generate_personas_from_kg
        from ragas.testset.synthesizers import default_query_distribution
        from ragas.testset.transforms import apply_transforms, default_transforms

        from rag_api.services.ai import (
            get_ragas_eval_embeddings,
            get_ragas_eval_llm,
        )
    except ImportError as exc:
        print(f"ERROR: Missing dependency — {exc}")
        print("       Install dev dependencies: uv sync --group dev")
        sys.exit(1)

    ragas_llm = get_ragas_eval_llm()
    ragas_embeddings = get_ragas_eval_embeddings()

    print(f"Loading eval DB manifest from {_MANIFEST_PATH}...")
    manifest = _load_manifest()
    print(
        f"  Manifest seeded_at={manifest.get('seeded_at')} "
        f"sources={len(manifest.get('sources', []))}"
    )

    print("Loading corpus from sample content modules (driven by manifest)...")
    docs = _load_corpus(manifest)
    if not docs:
        print("ERROR: No documents loaded from manifest — cannot generate dataset.")
        sys.exit(1)
    print(
        f"  Loaded {len(docs)} documents ({sum(len(d.page_content) for d in docs):,} chars)"
    )

    print("Initializing Ragas TestsetGenerator...")

    # Build the knowledge graph manually so we can adapt every transform's
    # prompts to the target language *before* applying them. Going through
    # generate_with_langchain_docs would re-run default English transforms.
    kg = KnowledgeGraph(
        nodes=[
            Node(
                type=NodeType.DOCUMENT,
                properties={
                    "page_content": d.page_content,
                    "document_metadata": d.metadata,
                },
            )
            for d in docs
        ]
    )

    # Build transforms and synthesizers using the shared ragas LLM/embeddings.
    # The native openai.OpenAI client underneath ragas_llm is not bound to any
    # event loop, so reusing it across ragas' per-phase asyncio.run() calls is
    # safe (unlike langchain_openai's lru-cached httpx.AsyncClient).
    transforms = default_transforms(
        documents=docs, llm=ragas_llm, embedding_model=ragas_embeddings
    )

    query_distribution = default_query_distribution(ragas_llm, kg)

    async def _adapt_prompts() -> None:
        for tr in transforms:
            if hasattr(tr, "adapt_prompts"):
                adapted = await tr.adapt_prompts(TARGET_LANGUAGE, llm=ragas_llm)
                tr.set_prompts(**adapted)
        for synthesizer, _ in query_distribution:
            if hasattr(synthesizer, "adapt_prompts"):
                adapted = await synthesizer.adapt_prompts(
                    TARGET_LANGUAGE, llm=ragas_llm
                )
                synthesizer.set_prompts(**adapted)

    print(f"Adapting transform + synthesizer prompts to '{TARGET_LANGUAGE}'...")
    asyncio.run(_adapt_prompts())

    print("Applying transforms (building knowledge graph)...")
    apply_transforms(kg, transforms, run_config=RunConfig())

    # Generate Spanish personas from the (now Spanish) KG summaries.
    print("Generating personas from knowledge graph...")
    persona_list = generate_personas_from_kg(kg=kg, llm=ragas_llm, num_personas=3)

    generator = TestsetGenerator(
        llm=ragas_llm,
        embedding_model=ragas_embeddings,
        knowledge_graph=kg,
    )
    generator.persona_list = persona_list

    testset_size = 60
    print(f"Generating {testset_size} Q&A pairs (this may take a few minutes)...")
    testset = generator.generate(
        testset_size=testset_size, query_distribution=query_distribution
    )

    df = testset.to_pandas()
    print(f"  Generated {len(df)} pairs")

    pairs = []
    for _, row in df.iterrows():
        question = row.get("question") or row.get("user_input", "")
        reference = row.get("ground_truth") or row.get("reference", "")
        contexts = row.get("contexts") or row.get("reference_contexts") or []
        evo_type = row.get("evolution_type") or row.get("synthesizer_name") or "simple"

        if not question or not reference:
            continue

        pairs.append(
            {
                "question": str(question),
                "reference": str(reference),
                "reference_contexts": [str(c) for c in contexts]
                if isinstance(contexts, list)
                else [],
                "metadata": {
                    "type": str(evo_type),
                    "topic": "",
                },
            }
        )

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": settings.AI_SERVICE_CHAT_EVAL_DEPLOYMENT,
        "corpus_manifest": {
            "seeded_at": manifest.get("seeded_at"),
            "collection": manifest.get("collection"),
            "sources": [
                {"topic": s.get("topic"), "file": s.get("file")}
                for s in manifest.get("sources", [])
            ],
        },
        "pairs": pairs,
    }

    out_path = REPO_ROOT / "tests" / "fixtures" / "eval_dataset_silver.json"
    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved {len(pairs)} pairs → {out_path}")
    print("Next steps:")
    print("  1. Review and curate the pairs (edit reference answers if needed)")
    print("  2. Commit tests/fixtures/eval_dataset_silver.json")
    print("  3. Run: make seed-eval-db && make run-eval")


if __name__ == "__main__":
    main()
