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
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Target language for generated questions/answers. Must match the source corpus
# language so the eval set realistically mirrors production traffic.
TARGET_LANGUAGE = "spanish"

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


def _load_corpus():
    """Load MEDIUM-size text corpus from sample content modules as LangChain Documents."""
    from langchain_core.documents import Document

    from tests.samples.content import (
        feature_engineering,
        embeddings,
        mlops_lifecycle,
        neural_architectures,
        gradient_descent,
        model_evaluation,
        ensemble_methods,
        transfer_learning,
        bias_variance,
    )

    modules = [
        feature_engineering,
        embeddings,
        mlops_lifecycle,
        neural_architectures,
        gradient_descent,
        model_evaluation,
        ensemble_methods,
        transfer_learning,
        bias_variance,
    ]

    docs = []
    for mod in modules:
        # Prefer MEDIUM text for richer evaluation corpus
        text = getattr(mod, "MEDIUM", None) or getattr(mod, "SMALL", None)
        if not text or not isinstance(text, str):
            print(f"  Skipping {mod.TOPIC}: no text content")
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "topic": mod.TOPIC,
                    "title": mod.TITLE,
                    "source_url": f"tests/samples/content/{mod.TOPIC}.py",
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
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.run_config import RunConfig
        from ragas.testset import TestsetGenerator
        from ragas.testset.graph import KnowledgeGraph, Node, NodeType
        from ragas.testset.persona import generate_personas_from_kg
        from ragas.testset.synthesizers import default_query_distribution
        from ragas.testset.transforms import apply_transforms, default_transforms
    except ImportError as exc:
        print(f"ERROR: Missing dependency — {exc}")
        print("       Install dev dependencies: uv sync --group dev")
        sys.exit(1)

    # langchain_openai uses an lru_cached default httpx.AsyncClient keyed by
    # (base_url, timeout), so every ChatOpenAI sharing those args reuses the
    # *same* client. Its connections get bound to whichever event loop first
    # touched it; ragas opens new asyncio.run() per phase, so on the next
    # phase the cached client tries to clean up old connections on a closed
    # loop and fails with "Event loop is closed".
    #
    # Fix: build a fresh httpx.AsyncClient (and sync counterpart) per phase
    # and pass them explicitly, bypassing langchain_openai's cache.
    import httpx

    def _make_llm_and_embeddings():
        http_async_client = httpx.AsyncClient()
        http_client = httpx.Client()
        chat_model = ChatOpenAI(
            base_url=settings.AI_SERVICE_ENDPOINT,
            api_key=settings.AI_SERVICE_API_KEY,
            model=settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME,
            temperature=0,
            max_retries=2,
            http_client=http_client,
            http_async_client=http_async_client,
        )
        embedding_model = OpenAIEmbeddings(
            base_url=settings.AI_SERVICE_ENDPOINT,
            model=settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
            api_key=settings.AI_SERVICE_API_KEY,
            http_client=http_client,
            http_async_client=http_async_client,
        )
        return (
            LangchainLLMWrapper(chat_model),
            LangchainEmbeddingsWrapper(embedding_model),
        )

    print("Loading corpus from sample content modules...")
    docs = _load_corpus()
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

    # build transforms + synthesizers with their own LLM instances,
    # and adapt their prompts to Spanish using a *separate* adapter LLM.
    # Each phase below uses its own fresh ChatOpenAI so async clients don't
    # leak across event loops.
    transforms_llm, transforms_embeddings = _make_llm_and_embeddings()
    transforms = default_transforms(
        documents=docs, llm=transforms_llm, embedding_model=transforms_embeddings
    )

    generation_llm, generation_embeddings = _make_llm_and_embeddings()
    query_distribution = default_query_distribution(generation_llm, kg)

    adapter_llm, _ = _make_llm_and_embeddings()

    async def _adapt_prompts() -> None:
        for tr in transforms:
            if hasattr(tr, "adapt_prompts"):
                adapted = await tr.adapt_prompts(TARGET_LANGUAGE, llm=adapter_llm)
                tr.set_prompts(**adapted)
        for synthesizer, _ in query_distribution:
            if hasattr(synthesizer, "adapt_prompts"):
                adapted = await synthesizer.adapt_prompts(
                    TARGET_LANGUAGE, llm=adapter_llm
                )
                synthesizer.set_prompts(**adapted)

    print(f"Adapting transform + synthesizer prompts to '{TARGET_LANGUAGE}'...")
    asyncio.run(_adapt_prompts())

    print("Applying transforms (building knowledge graph)...")
    apply_transforms(kg, transforms, run_config=RunConfig())

    # Generate Spanish personas from the (now Spanish) KG summaries.
    print("Generating personas from knowledge graph...")
    persona_llm, _ = _make_llm_and_embeddings()
    persona_list = generate_personas_from_kg(
        kg=kg, llm=persona_llm, num_personas=3
    )

    generator = TestsetGenerator(
        llm=generation_llm,
        embedding_model=generation_embeddings,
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
        "model": settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME,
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
