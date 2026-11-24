"""Clean up orphaned rows across the vector collection, `document_chunks`,
and `document_sources`.

The schema enforces a single cascade chain: `document_sources` →
`document_chunks` via FK + CASCADE. The langchain_postgres collection table
(named by `VECTORSTORE_COLLECTION_NAME`) is linked logically through
`langchain_id::text = document_chunks.id` with no FK, so vector rows do not
cascade-delete and can dangle after failed indexing runs or manual SQL.

Three orphan categories (scoped to T = settings.VECTORSTORE_COLLECTION_NAME):

  vector  — rows in T whose langchain_id has no matching document_chunks.id
  chunks  — rows in document_chunks whose document_source_id is missing
            (defensive; cascade should prevent this). Also removes the
            corresponding rows in T.
  drift   — rows in T whose chunk's document_sources.pgvector_table_name
            differs from T. The vector lives in the wrong collection;
            removed from T only (the chunk belongs to a different collection).

Usage:
    uv run python scripts/cleanup_orphan_chunks.py                    # dry-run, all categories
    uv run python scripts/cleanup_orphan_chunks.py --apply            # perform deletes
    uv run python scripts/cleanup_orphan_chunks.py --category vector  # restrict
    uv run python scripts/cleanup_orphan_chunks.py --limit 1000       # cap per category
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import Sequence

from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CATEGORIES = ("vector", "chunks", "drift")
SAMPLE_SIZE = 10


def _format_samples(rows: Sequence[tuple]) -> str:
    return ", ".join(repr(r) for r in rows[:SAMPLE_SIZE])


async def _cleanup_vector(session, table: str, limit: int | None, apply: bool) -> None:
    limit_clause = "LIMIT :lim" if limit else ""
    params: dict = {}
    if limit:
        params["lim"] = limit
    rows = (
        await session.execute(
            text(
                f"""
                SELECT v.langchain_id::text AS id
                FROM {table} v
                LEFT JOIN document_chunks dc ON dc.id = v.langchain_id::text
                WHERE dc.id IS NULL
                {limit_clause}
                """
            ),
            params,
        )
    ).all()
    ids = [r.id for r in rows]
    logger.info("[vector] found %d dangling vector row(s)", len(ids))
    if ids:
        logger.info("[vector] sample ids: %s", _format_samples([r.id for r in rows]))
    if apply and ids:
        result = await session.execute(
            text(f"DELETE FROM {table} WHERE langchain_id::text = ANY(:ids)"),
            {"ids": ids},
        )
        logger.info("[vector] deleted %d row(s) from %s", result.rowcount, table)


async def _cleanup_chunks(session, table: str, limit: int | None, apply: bool) -> None:
    limit_clause = "LIMIT :lim" if limit else ""
    params: dict = {}
    if limit:
        params["lim"] = limit
    rows = (
        await session.execute(
            text(
                f"""
                SELECT dc.id, dc.document_source_id::text AS source_uuid
                FROM document_chunks dc
                LEFT JOIN document_sources ds ON ds.id = dc.document_source_id
                WHERE ds.id IS NULL
                {limit_clause}
                """
            ),
            params,
        )
    ).all()
    ids = [r.id for r in rows]
    logger.info("[chunks] found %d chunk row(s) with no document_sources", len(ids))
    if ids:
        logger.info(
            "[chunks] sample (chunk_id, missing_source_uuid): %s",
            _format_samples([(r.id, r.source_uuid) for r in rows]),
        )
    if apply and ids:
        # Delete vector rows first to shrink the orphan window, then chunks.
        vec_result = await session.execute(
            text(f"DELETE FROM {table} WHERE langchain_id::text = ANY(:ids)"),
            {"ids": ids},
        )
        chunk_result = await session.execute(
            text("DELETE FROM document_chunks WHERE id = ANY(:ids)"),
            {"ids": ids},
        )
        logger.info(
            "[chunks] deleted %d vector row(s) and %d chunk row(s)",
            vec_result.rowcount,
            chunk_result.rowcount,
        )


async def _cleanup_drift(session, table: str, limit: int | None, apply: bool) -> None:
    limit_clause = "LIMIT :lim" if limit else ""
    params: dict = {"table_name": table}
    if limit:
        params["lim"] = limit
    rows = (
        await session.execute(
            text(
                f"""
                SELECT
                    v.langchain_id::text AS id,
                    ds.source_id AS source_id,
                    ds.pgvector_table_name AS chunk_collection
                FROM {table} v
                JOIN document_chunks dc ON dc.id = v.langchain_id::text
                JOIN document_sources ds ON ds.id = dc.document_source_id
                WHERE ds.pgvector_table_name IS DISTINCT FROM :table_name
                {limit_clause}
                """
            ),
            params,
        )
    ).all()
    ids = [r.id for r in rows]
    logger.info(
        "[drift] found %d vector row(s) whose chunk belongs to another collection",
        len(ids),
    )
    if ids:
        logger.info(
            "[drift] sample (vec_id, source_id, chunk_collection): %s",
            _format_samples([(r.id, r.source_id, r.chunk_collection) for r in rows]),
        )
    if apply and ids:
        result = await session.execute(
            text(f"DELETE FROM {table} WHERE langchain_id::text = ANY(:ids)"),
            {"ids": ids},
        )
        logger.info("[drift] deleted %d row(s) from %s", result.rowcount, table)


async def _main(category: str, limit: int | None, apply: bool) -> None:
    from rag_api.config import Settings

    settings = Settings()
    table = settings.VECTORSTORE_COLLECTION_NAME
    engine = create_async_engine(str(settings.DATABASE_URI))
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    logger.info(
        "Collection: %r | mode: %s | category: %s | limit: %s",
        table,
        "APPLY" if apply else "dry-run",
        category,
        limit if limit else "none",
    )

    selected = CATEGORIES if category == "all" else (category,)
    handlers = {
        "vector": _cleanup_vector,
        "chunks": _cleanup_chunks,
        "drift": _cleanup_drift,
    }

    try:
        for cat in selected:
            async with factory() as session:
                async with session.begin():
                    await handlers[cat](session, table, limit, apply)
    finally:
        await engine.dispose()

    if not apply:
        logger.info("Dry-run complete — re-run with --apply to delete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform deletes. Without this flag the script only reports counts.",
    )
    parser.add_argument(
        "--category",
        choices=("all", *CATEGORIES),
        default="all",
        help="Restrict cleanup to a single orphan category (default: all).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap rows examined per category. Useful for staged cleanup on large tables.",
    )
    args = parser.parse_args()
    asyncio.run(_main(args.category, args.limit, args.apply))
