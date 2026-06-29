"""
Unit tests for FeedbackInput and FeedbackResponse Pydantic models.

Pure validation tests — no external services, no mocks.
"""

import pytest
from pydantic import ValidationError

pytestmark = pytest.mark.unit


class TestFeedbackInputValidator:
    """Validate FeedbackInput.score field validator."""

    def test_thumbs_up_score_accepted(self):
        from rag_api.models.feedback import FeedbackInput

        obj = FeedbackInput(message_id="m1", thread_id="t1", score=1)
        assert obj.score == 1

    def test_thumbs_down_score_accepted(self):
        from rag_api.models.feedback import FeedbackInput

        obj = FeedbackInput(message_id="m1", thread_id="t1", score=0)
        assert obj.score == 0

    @pytest.mark.parametrize("bad_score", [-1, 2, 5, -100])
    def test_invalid_scores_rejected(self, bad_score):
        from rag_api.models.feedback import FeedbackInput

        with pytest.raises(ValidationError):
            FeedbackInput(message_id="m1", thread_id="t1", score=bad_score)

    def test_error_message_mentions_valid_range(self):
        from rag_api.models.feedback import FeedbackInput

        with pytest.raises(ValidationError) as exc_info:
            FeedbackInput(message_id="m1", thread_id="t1", score=99)
        error_str = str(exc_info.value)
        assert "0" in error_str
        assert "1" in error_str

    def test_default_feedback_scope_is_message(self):
        from rag_api.models.feedback import FeedbackInput

        obj = FeedbackInput(message_id="m1", thread_id="t1", score=1)
        assert obj.feedback_scope == "message"

    def test_conversation_scope_accepted(self):
        from rag_api.models.feedback import FeedbackInput

        obj = FeedbackInput(
            message_id="m1", thread_id="t1", score=0, feedback_scope="conversation"
        )
        assert obj.feedback_scope == "conversation"


class TestFeedbackInputLengthBounds:
    """max_length on user-supplied strings."""

    def test_oversized_comment_rejected(self):
        from rag_api.models.feedback import FeedbackInput

        with pytest.raises(ValidationError):
            FeedbackInput(
                message_id="m1", thread_id="t1", score=1, comment="x" * 2001
            )

    def test_boundary_comment_accepted(self):
        from rag_api.models.feedback import FeedbackInput

        obj = FeedbackInput(
            message_id="m1", thread_id="t1", score=1, comment="x" * 2000
        )
        assert len(obj.comment) == 2000

    def test_oversized_message_id_rejected(self):
        from rag_api.models.feedback import FeedbackInput

        with pytest.raises(ValidationError):
            FeedbackInput(message_id="x" * 256, thread_id="t1", score=1)


class TestChatModelLengthBounds:
    """chat input bounds."""

    def test_oversized_input_string_rejected(self):
        from rag_api.models.chat import CreateResponseRequest

        with pytest.raises(ValidationError):
            CreateResponseRequest(input="x" * 8001)

    def test_boundary_input_string_accepted(self):
        from rag_api.models.chat import CreateResponseRequest

        obj = CreateResponseRequest(input="x" * 8000)
        assert obj.input_text == "x" * 8000

    def test_too_many_input_items_rejected(self):
        from rag_api.models.chat import CreateResponseRequest, TextInputItem

        items = [TextInputItem(content="hi") for _ in range(21)]
        with pytest.raises(ValidationError):
            CreateResponseRequest(input=items)

    def test_oversized_text_item_content_rejected(self):
        from rag_api.models.chat import TextInputItem

        with pytest.raises(ValidationError):
            TextInputItem(content="x" * 8001)


class TestMemoryItemLengthBounds:
    """memory bounds."""

    def test_oversized_content_rejected(self):
        from rag_api.models.memory import MemoryItem

        with pytest.raises(ValidationError):
            MemoryItem(key="k", content="x" * 4001)

    def test_oversized_key_rejected(self):
        from rag_api.models.memory import MemoryItem

        with pytest.raises(ValidationError):
            MemoryItem(key="x" * 101, content="hi")


class TestEnqueueRequestLengthBounds:
    """indexing bounds."""

    def test_oversized_source_id_rejected(self):
        from rag_api.models.indexing import EnqueueRequest

        with pytest.raises(ValidationError):
            EnqueueRequest(source_type="content", source_id="x" * 256)

    def test_oversized_source_type_rejected(self):
        from rag_api.models.indexing import EnqueueRequest

        with pytest.raises(ValidationError):
            EnqueueRequest(source_type="x" * 51, source_id="abc")
