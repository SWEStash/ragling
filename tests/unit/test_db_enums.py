"""
Unit tests for the column vocabularies in rag_api/models/db.py.

These enums replaced bare string literals, but the columns are still plain
VARCHAR(20) with no CHECK constraint — nothing in the database enforces the
value set. These tests are that enforcement:

- The frozen value sets catch a renamed, retyped, added or removed member.
- The formatting contract catches a switch back to the `(str, Enum)` idiom,
  which would silently corrupt the index predicate and the retry-endpoint
  error detail.
- The compiled index predicate catches the one failure that is both
  catastrophic and invisible: a partial index that matches zero rows.
"""

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from rag_api.models.db import (
    DocumentSource,
    DocumentSourceStatus,
    IndexingJobStatus,
    IndexingOperation,
    IndexingQueue,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Frozen value sets
# ---------------------------------------------------------------------------


def test_indexing_job_status_values():
    assert {m.value for m in IndexingJobStatus} == {
        "pending",
        "processing",
        "completed",
        "failed",
        "cancelled",
    }


def test_indexing_operation_values():
    assert {m.value for m in IndexingOperation} == {
        "index",
        "reindex",
        "disable",
        "delete",
    }


def test_document_source_status_values():
    assert {m.value for m in DocumentSourceStatus} == {
        "pending",
        "indexed",
        "stale",
        "archived",
        "error",
    }


# ---------------------------------------------------------------------------
# Formatting contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "member, expected",
    [
        (IndexingJobStatus.PENDING, "pending"),
        (IndexingOperation.DISABLE, "disable"),
        (DocumentSourceStatus.INDEXED, "indexed"),
    ],
)
def test_members_format_as_bare_value(member, expected):
    """Guards against switching these to the `(str, Enum)` idiom.

    A `(str, Enum)` member formats as "IndexingJobStatus.PENDING", which would
    break the f-string index predicate in db.py, the raw SQL in
    scripts/reindex_all.py and the 409 detail in routers/indexing.py.
    """
    assert f"{member}" == expected
    assert str(member) == expected
    assert member == expected


def test_members_are_usable_as_plain_str_dict_keys():
    """_OPERATION_PRECEDENCE is keyed by members but looked up with DB strings."""
    precedence: dict[str, int] = {
        IndexingOperation.INDEX: 1,
        IndexingOperation.DELETE: 3,
    }
    assert precedence.get("index") == 1
    assert precedence.get("delete") == 3


# ---------------------------------------------------------------------------
# Emitted DDL
# ---------------------------------------------------------------------------


def test_pending_partial_index_predicate_is_unchanged():
    """The worker's polling index must keep matching pending rows.

    A wrong predicate here is valid SQL that silently matches nothing, so the
    queue would appear to stall with no error anywhere.
    """
    index = next(
        i for i in IndexingQueue.__table__.indexes if i.name == "ix_indexing_queue_pending"
    )
    ddl = str(CreateIndex(index).compile(dialect=postgresql.dialect()))
    assert "WHERE status = 'pending'" in ddl


@pytest.mark.parametrize(
    "table, column, expected_default",
    [
        (IndexingQueue.__table__, "status", "'pending'"),
        (IndexingQueue.__table__, "operation", "'index'"),
        (DocumentSource.__table__, "status", "'pending'"),
    ],
)
def test_server_defaults_are_unchanged(table, column, expected_default):
    """Enum members are used as server_default; the DDL must stay literal."""
    ddl = str(CreateTable(table).compile(dialect=postgresql.dialect()))
    line = next(ln for ln in ddl.splitlines() if ln.strip().startswith(f"{column} "))
    assert f"DEFAULT {expected_default}" in line
