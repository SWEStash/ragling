"""Index documents into a separate collection for end-to-end tests and evaluation.

Goes through the real indexing pipeline, so what is evaluated is what production
would store. Production content is never touched: every target has its own
collection.

Usage:
    uv run python scripts/seed_database.py eval            # sample corpus
    uv run python scripts/seed_database.py e2e --clean     # remove it first
    uv run python scripts/seed_database.py benchmark        # larger, harder corpus
    uv run python scripts/seed_database.py own --files ~/my-documents

The last form evaluates the assistant on your own content. Nothing in that
folder is copied into the repository.
"""

import argparse
import asyncio
import importlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select, text

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.usage import record_usage  # noqa: E402

SAMPLES = REPO_ROOT / "tests" / "samples" / "generated"
BENCHMARK = REPO_ROOT / "tests" / "benchmark"
MANIFESTS = REPO_ROOT / "tests" / "fixtures"
TARGETS = {
    "eval": ("rag_eval", "eval_db_manifest.json"),
    "e2e": ("rag_e2e", "e2e_db_manifest.json"),
    "benchmark": ("rag_benchmark", "benchmark_db_manifest.json"),
    "own": ("rag_own_eval", "own_db_manifest.json"),
}


def _sample_files(size: str) -> list[Path]:
    # Sizes are nested (medium contains small), so only one per topic is indexed.
    return sorted(SAMPLES.glob(f"*_{size}.*"))


def _benchmark_descriptions() -> dict[str, dict]:
    files = (BENCHMARK / "questions").glob("*.json")
    batches = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return {doc["id"]: doc for batch in batches for doc in batch.get("documents", [])}


def _describe(path: Path) -> tuple[str, dict]:
    """Title and metadata: those written for our own corpora, else the file name."""
    if path.parent == BENCHMARK / "documents":
        doc = _benchmark_descriptions()[path.stem]
        return doc["title"], {k: doc[k] for k in ("authors", "tags", "published_at")}
    if path.parent != SAMPLES:
        return path.stem, {}
    module = importlib.import_module(
        f"tests.samples.content.{path.stem.rpartition('_')[0]}"
    )
    return module.TITLE, dict(module.METADATA)


async def _clean(session, collection: str) -> None:
    from rag_api.config import get_settings
    from rag_api.models.db import DocumentSource
    from rag_api.services.storage import UploadStore

    store = UploadStore(get_settings().UPLOAD_DIR)
    ids = await session.scalars(
        select(DocumentSource.id).where(DocumentSource.source_type == collection)
    )
    for document_id in ids.all():
        store.prune(document_id, keep=[])
    await session.execute(
        text("DELETE FROM document_sources WHERE source_type = :name"),
        {"name": collection},
    )
    # The name comes from TARGETS, never from the command line.
    await session.execute(text(f"DELETE FROM {collection}"))
    await session.commit()


async def _index(path: Path, collection: str, vector_store, settings) -> dict:
    from rag_api.database import AsyncSessionDB
    from rag_api.models.db import DocumentSource, IndexingQueue
    from rag_api.services.indexing import IndexingService
    from rag_api.services.storage import UploadStore

    external_id = path.stem
    async with AsyncSessionDB() as session:
        doc = await session.scalar(
            select(DocumentSource).where(
                DocumentSource.source_type == collection,
                DocumentSource.source_id == external_id,
            )
        )
        if doc is None:
            doc = DocumentSource(
                id=uuid4(),
                source_type=collection,
                source_id=external_id,
                pgvector_table_name=collection,
            )
            session.add(doc)
        store = UploadStore(settings.UPLOAD_DIR)
        with path.open("rb") as stream:
            stored, size = store.save(
                doc.id,
                stream,
                path.suffix.lower(),
                settings.INDEXING_MAX_DOWNLOAD_BYTES,
            )
        doc.title, doc.metadata_ = _describe(path)
        doc.inputs = [{"kind": "file", "name": path.name, "path": stored, "size": size}]
        await session.commit()
        store.prune(doc.id, keep=[stored])

        # Not queued: a running worker would index it into its own collection.
        job = IndexingQueue(
            document_source_id=doc.id, source_type=collection, source_id=external_id
        )
        await IndexingService(session, vector_store, settings)._handle_index(job)
        await session.commit()
        print(f"  {path.name}: {doc.chunk_count} chunks", flush=True)
        return {"id": external_id, "file": path.name, "chunks": doc.chunk_count}


async def _main(target: str, files: list[Path], clean: bool, jobs: int) -> None:
    from rag_api.config import get_settings
    from rag_api.database import AsyncSessionDB, engine_async
    from rag_api.services.ai import embedding_model
    from rag_api.services.indexing import seed_active_embedding_model
    from rag_api.services.vector_store import open_vector_store

    settings = get_settings()
    collection, manifest_name = TARGETS[target]
    vector_store = await open_vector_store(
        engine_async,
        embedding_model,
        collection,
        settings.AI_SERVICE_EMBEDDING_DIMENSIONS,
    )
    async with AsyncSessionDB() as session:
        await seed_active_embedding_model(session, settings)
        if clean:
            await _clean(session, collection)

    limit = asyncio.Semaphore(jobs)

    async def bounded(path: Path) -> dict:
        async with limit:
            return await _index(path, collection, vector_store, settings)

    print(f"Indexing {len(files)} file(s) into {collection}")
    with record_usage() as usage:
        sources = await asyncio.gather(*(bounded(path) for path in files))
    manifest = {
        "collection": collection,
        "embedding_model": settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME,
        "seeded_at": datetime.now(UTC).isoformat(),
        "sources": sources,
        "usage": usage.as_rows(),
    }
    path = MANIFESTS / manifest_name
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Done. Manifest: {path.relative_to(REPO_ROOT)}")
    await engine_async.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--files", type=Path, help="Folder to index (target: own)")
    parser.add_argument(
        "--size", default="medium", choices=["small", "medium", "large"]
    )
    parser.add_argument("--clean", action="store_true", help="Empty the target first")
    parser.add_argument("--jobs", type=int, default=3, help="Files at the same time")
    args = parser.parse_args()
    if (args.target == "own") != bool(args.files):
        parser.error("--files goes with the 'own' target, and only with it")

    if args.files:
        from rag_api.services.indexing import UPLOAD_EXTENSIONS

        paths = sorted(
            p
            for p in args.files.expanduser().rglob("*")
            if p.is_file() and p.suffix.lower() in UPLOAD_EXTENSIONS
        )
    elif args.target == "benchmark":
        paths = sorted((BENCHMARK / "documents").glob("*.md"))
    else:
        paths = _sample_files(args.size)
    if not paths:
        parser.error("No files to index. For the samples run: make generate-samples")
    asyncio.run(_main(args.target, paths, args.clean, args.jobs))
