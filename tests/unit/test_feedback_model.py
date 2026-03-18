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
