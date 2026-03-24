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

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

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
        from ragas.testset import TestsetGenerator
    except ImportError as exc:
        print(f"ERROR: Missing dependency — {exc}")
        print("       Install dev dependencies: uv sync --group dev")
        sys.exit(1)

    chat_model = ChatOpenAI(
        base_url=settings.AI_SERVICE_ENDPOINT,
        api_key=settings.AI_SERVICE_API_KEY,
        model=settings.AI_SERVICE_CHAT_DEPLOYMENT_NAME,
        api_version=settings.AI_SERVICE_CHAT_API_VERSION,
        temperature=0,
        max_retries=2,
    )
    embedding_model = OpenAIEmbeddings(
        base_url=settings.AI_SERVICE_ENDPOINT,
        model=settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
        api_version=settings.AI_SERVICE_EMBEDDING_API_VERSION,
        api_key=settings.AI_SERVICE_API_KEY,
    )

    print("Loading corpus from sample content modules...")
    docs = _load_corpus()
    print(
        f"  Loaded {len(docs)} documents ({sum(len(d.page_content) for d in docs):,} chars)"
    )

    print("Initializing Ragas TestsetGenerator...")
    generator = TestsetGenerator(
        llm=LangchainLLMWrapper(chat_model),
        embedding_model=LangchainEmbeddingsWrapper(embedding_model),
    )

    testset_size = 60
    print(f"Generating {testset_size} Q&A pairs (this may take a few minutes)...")
    testset = generator.generate_with_langchain_docs(docs, testset_size=testset_size)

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
