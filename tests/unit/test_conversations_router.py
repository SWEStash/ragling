"""
Unit tests for rag_api/routers/conversations.py pure helpers.

Covers:
- _db_conv_to_object: ORM → ConversationObject mapping
- _msg_to_item: LangGraph message → ConversationItem mapping
- _get_owned_conversation: UUID parsing, 404, 403 ownership check
"""

import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_conversation(user_id=None, is_archived=False, created_at=None, metadata=None):
    conv = MagicMock()
    conv.id = uuid4()
    conv.user_id = user_id or uuid4()
    conv.is_archived = is_archived
    conv.created_at = created_at
    conv.title = "Test conv"
    conv.metadata_ = metadata
    return conv


def _make_user(user_id=None):
    user = MagicMock()
    user.id = user_id or uuid4()
    return user


# ---------------------------------------------------------------------------
# TestDbConvToObject
# ---------------------------------------------------------------------------


class TestDbConvToObject:
    def test_active_conversation(self):
        from rag_api.routers.conversations import _db_conv_to_object

        conv = _make_conversation(is_archived=False)
        obj = _db_conv_to_object(conv)
        assert obj.status == "active"

    def test_archived_conversation(self):
        from rag_api.routers.conversations import _db_conv_to_object

        conv = _make_conversation(is_archived=True)
        obj = _db_conv_to_object(conv)
        assert obj.status == "archived"

    def test_created_at_from_timestamp(self):
        from rag_api.routers.conversations import _db_conv_to_object

        ts = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        conv = _make_conversation(created_at=ts)
        obj = _db_conv_to_object(conv)
        assert obj.created_at == int(ts.timestamp())

    def test_created_at_fallback_when_none(self):
        from rag_api.routers.conversations import _db_conv_to_object

        conv = _make_conversation(created_at=None)
        before = int(time.time())
        obj = _db_conv_to_object(conv)
        after = int(time.time())
        assert before <= obj.created_at <= after + 1

    def test_id_is_string(self):
        from rag_api.routers.conversations import _db_conv_to_object

        conv = _make_conversation()
        obj = _db_conv_to_object(conv)
        assert isinstance(obj.id, str)

    def test_metadata_passed_through(self):
        from rag_api.routers.conversations import _db_conv_to_object

        meta = {"key": "value"}
        conv = _make_conversation(metadata=meta)
        obj = _db_conv_to_object(conv)
        assert obj.metadata == meta


# ---------------------------------------------------------------------------
# TestMsgToItem
# ---------------------------------------------------------------------------


class TestMsgToItem:
    def _make_msg(self, type_, content="hello"):
        msg = MagicMock()
        msg.id = f"msg-{uuid4()}"
        msg.type = type_
        msg.content = content
        return msg

    def test_human_message_returns_user_item(self):
        from rag_api.models.chat import UserConversationItem
        from rag_api.routers.conversations import _msg_to_item

        msg = self._make_msg("human", "Hello?")
        item = _msg_to_item(msg)
        assert isinstance(item, UserConversationItem)
        assert item.role == "user"

    def test_ai_message_returns_assistant_item(self):
        from rag_api.models.chat import AssistantConversationItem
        from rag_api.routers.conversations import _msg_to_item

        msg = self._make_msg("ai", "Answer")
        item = _msg_to_item(msg)
        assert isinstance(item, AssistantConversationItem)
        assert item.role == "assistant"

    def test_assistant_item_includes_sources(self):
        from rag_api.routers.conversations import _msg_to_item

        msg = self._make_msg("ai")
        sources = ["http://example.com/doc1", "http://example.com/doc2"]
        item = _msg_to_item(msg, sources=sources)
        assert len(item.sources) == 2

    def test_message_id_preserved(self):
        from rag_api.routers.conversations import _msg_to_item

        msg = self._make_msg("human")
        item = _msg_to_item(msg)
        assert item.id == msg.id

    def test_non_string_content_is_stringified(self):
        from rag_api.routers.conversations import _msg_to_item

        msg = self._make_msg("ai", content=["part1", "part2"])
        item = _msg_to_item(msg)
        assert isinstance(item.content[0].text, str)


# ---------------------------------------------------------------------------
# TestGetOwnedConversation
# ---------------------------------------------------------------------------


class TestGetOwnedConversation:
    async def test_invalid_uuid_raises_404(self):
        from rag_api.routers.conversations import _get_owned_conversation

        db = AsyncMock()
        user = _make_user()

        with pytest.raises(HTTPException) as exc_info:
            await _get_owned_conversation("not-a-uuid", db, user)
        assert exc_info.value.status_code == 404
        assert "not-a-uuid" in exc_info.value.detail

    async def test_missing_conversation_raises_404(self):
        from rag_api.routers.conversations import _get_owned_conversation

        db = AsyncMock()
        db.get = AsyncMock(return_value=None)
        user = _make_user()
        conv_id = str(uuid4())

        with pytest.raises(HTTPException) as exc_info:
            await _get_owned_conversation(conv_id, db, user)
        assert exc_info.value.status_code == 404
        assert conv_id in exc_info.value.detail

    async def test_wrong_owner_raises_403(self):
        from rag_api.routers.conversations import _get_owned_conversation

        owner_id = uuid4()
        other_id = uuid4()
        conv = _make_conversation(user_id=owner_id)
        db = AsyncMock()
        db.get = AsyncMock(return_value=conv)
        user = _make_user(user_id=other_id)

        with pytest.raises(HTTPException) as exc_info:
            await _get_owned_conversation(str(uuid4()), db, user)
        assert exc_info.value.status_code == 403

    async def test_correct_owner_returns_conversation(self):
        from rag_api.routers.conversations import _get_owned_conversation

        owner_id = uuid4()
        conv = _make_conversation(user_id=owner_id)
        db = AsyncMock()
        db.get = AsyncMock(return_value=conv)
        user = _make_user(user_id=owner_id)

        result = await _get_owned_conversation(str(uuid4()), db, user)
        assert result is conv

    async def test_404_detail_contains_conversation_id(self):
        from rag_api.routers.conversations import _get_owned_conversation

        db = AsyncMock()
        db.get = AsyncMock(return_value=None)
        user = _make_user()
        conv_id = str(uuid4())

        with pytest.raises(HTTPException) as exc_info:
            await _get_owned_conversation(conv_id, db, user)
        assert conv_id in exc_info.value.detail
