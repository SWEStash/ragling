"""
Generate a synthetic evaluation dataset using Ragas TestsetGenerator.

One-time script that produces Q&A pairs from the indexed documents.

Usage:
    make generate-eval-data
    # or directly:
    uv run python scripts/generate_eval_dataset.py --target eval --language english

Prerequisites:
    - Real AI credentials configured in .env (AI_SERVICE_API_KEY must not be "test-key")

Output:
    tests/fixtures/eval_dataset_silver.json (sample corpus)
    tests/fixtures/eval_dataset_own.json (your own documents, git-ignored)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

_FIXTURES = REPO_ROOT / "tests" / "fixtures"
_TARGETS = {
    "eval": ("eval_db_manifest.json", "eval_dataset_silver.json"),
    "own": ("own_db_manifest.json", "eval_dataset_own.json"),
}


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


def _load_manifest(path: Path) -> dict:
    """Load the eval DB seed manifest or fail fast with a clear message."""
    if not path.exists():
        print(f"ERROR: Eval DB manifest not found at {path}")
        print("       Seed it first: make seed-eval-db")
        sys.exit(1)
    return json.loads(path.read_text(encoding="utf-8"))


async def _load_corpus(collection: str) -> list:
    """Read the indexed documents again, exactly as the indexer read them."""
    from sqlalchemy import select

    from rag_api.config import get_settings
    from rag_api.database import AsyncSessionDB, engine_async
    from rag_api.models.db import DocumentSource
    from rag_api.services.indexing import IndexingService

    docs = []
    async with AsyncSessionDB() as session:
        svc = IndexingService(session, vector_store=None, settings=get_settings())
        sources = await session.scalars(
            select(DocumentSource)
            .where(DocumentSource.pgvector_table_name == collection)
            .order_by(DocumentSource.source_id)
        )
        for source in sources.all():
            loaded, _ = await svc._load_inputs(source)
            for doc in loaded:
                doc.metadata = {"title": source.title, "source_id": source.source_id}
            docs.extend(loaded)
    await engine_async.dispose()
    return docs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(target: str, language: str, testset_size: int) -> None:
    manifest_name, output_name = _TARGETS[target]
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
        from ragas.testset.transforms import (
            HeadlineSplitter,
            apply_transforms,
            default_transforms,
        )

        from rag_api.services.ai import (
            chat_model_eval,
            get_ragas_eval_embeddings,
        )
    except ImportError as exc:
        print(f"ERROR: Missing dependency — {exc}")
        print("       Install dev dependencies: uv sync --group dev")
        sys.exit(1)

    ragas_llm = chat_model_eval
    ragas_embeddings = get_ragas_eval_embeddings()

    print(f"Loading eval DB manifest from {manifest_name}...")
    manifest = _load_manifest(_FIXTURES / manifest_name)
    print(
        f"  Manifest seeded_at={manifest.get('seeded_at')} "
        f"sources={len(manifest.get('sources', []))}"
    )

    print("Reading the indexed documents...")
    docs = asyncio.run(_load_corpus(manifest["collection"]))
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

    # Ragas stops when its model finds no headings in a document.
    def _ensure_headlines(node) -> bool:
        node.properties.setdefault("headlines", [])
        return True

    for transform in transforms:
        if isinstance(transform, HeadlineSplitter):
            transform.filter_nodes = _ensure_headlines

    query_distribution = default_query_distribution(ragas_llm, kg)

    async def _adapt_prompts() -> None:
        for tr in transforms:
            if hasattr(tr, "adapt_prompts"):
                adapted = await tr.adapt_prompts(language, llm=ragas_llm)
                tr.set_prompts(**adapted)
        for synthesizer, _ in query_distribution:
            if hasattr(synthesizer, "adapt_prompts"):
                adapted = await synthesizer.adapt_prompts(language, llm=ragas_llm)
                synthesizer.set_prompts(**adapted)

    print(f"Adapting transform + synthesizer prompts to '{language}'...")
    asyncio.run(_adapt_prompts())

    print("Applying transforms (building knowledge graph)...")
    apply_transforms(kg, transforms, run_config=RunConfig())

    # Personas come from the summaries in the graph.
    print("Generating personas from knowledge graph...")
    persona_list = generate_personas_from_kg(kg=kg, llm=ragas_llm, num_personas=3)

    generator = TestsetGenerator(
        llm=ragas_llm,
        embedding_model=ragas_embeddings,
        knowledge_graph=kg,
    )
    generator.persona_list = persona_list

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
        "model": settings.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME,
        "corpus_manifest": {
            "seeded_at": manifest.get("seeded_at"),
            "collection": manifest.get("collection"),
            "sources": [
                {"id": s.get("id"), "file": s.get("file")}
                for s in manifest.get("sources", [])
            ],
        },
        "pairs": pairs,
    }

    out_path = _FIXTURES / output_name
    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved {len(pairs)} pairs → {out_path}")
    print("Next steps:")
    print("  1. Review and curate the pairs (edit reference answers if needed)")
    print("  2. Commit the file, unless it was made from private documents")
    print("  3. Run: make run-eval (or make run-own-eval)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--target", choices=_TARGETS, default="eval")
    parser.add_argument("--language", default="english", help="Language to ask in")
    parser.add_argument("--size", type=int, default=60, help="Questions to generate")
    args = parser.parse_args()
    main(args.target, args.language, args.size)
