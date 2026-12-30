"""
Unit tests for rag_api/services/ai.py.

Tests cover:
- SummaryWithLanguage Pydantic model
- generate_summary_with_language: structured output, prompt construction
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

pytestmark = pytest.mark.unit


class TestGenerateSummaryWithLanguage:
    async def test_returns_summary_with_language_instance(self):
        """generate_summary_with_language returns a SummaryWithLanguage object."""
        from rag_api.services.ai import (
            SummaryWithLanguage,
            generate_summary_with_language,
        )

        expected = SummaryWithLanguage(summary="A summary.", language="es")
        structured_model = MagicMock()
        structured_model.ainvoke = AsyncMock(return_value=expected)
        model = MagicMock()
        model.with_structured_output.return_value = structured_model

        result = await generate_summary_with_language(
            text="Test text about neural networks.",
            title="Model Basics",
            model=model,
        )

        assert isinstance(result, SummaryWithLanguage)
        assert result.summary == "A summary."
        assert result.language == "es"
        model.with_structured_output.assert_called_once_with(SummaryWithLanguage)

    async def test_includes_title_in_human_message(self):
        """When title is provided, the HumanMessage content includes the title."""
        from langchain_core.messages import HumanMessage

        from rag_api.services.ai import (
            SummaryWithLanguage,
            generate_summary_with_language,
        )

        captured_messages = []

        async def _fake_ainvoke(messages):
            captured_messages.extend(messages)
            return SummaryWithLanguage(summary="s", language="es")

        structured_model = MagicMock()
        structured_model.ainvoke = _fake_ainvoke
        model = MagicMock()
        model.with_structured_output.return_value = structured_model

        await generate_summary_with_language(
            text="Content.", title="My Title", model=model
        )

        human_msgs = [m for m in captured_messages if isinstance(m, HumanMessage)]
        assert human_msgs, "No HumanMessage found in prompt"
        assert "My Title" in human_msgs[0].content

    async def test_omits_title_when_not_provided(self):
        """When title is None, HumanMessage does not include a quoted title."""
        from langchain_core.messages import HumanMessage

        from rag_api.services.ai import (
            SummaryWithLanguage,
            generate_summary_with_language,
        )

        captured_messages = []

        async def _fake_ainvoke(messages):
            captured_messages.extend(messages)
            return SummaryWithLanguage(summary="s", language="en")

        structured_model = MagicMock()
        structured_model.ainvoke = _fake_ainvoke
        model = MagicMock()
        model.with_structured_output.return_value = structured_model

        await generate_summary_with_language(text="Content.", model=model)

        human_msgs = [m for m in captured_messages if isinstance(m, HumanMessage)]
        assert human_msgs
        assert '""' not in human_msgs[0].content

    async def test_language_comes_first_and_none_is_suggested(self):
        """Asked for the summary first, with 'es' as the example, gpt-6-luna took 9% of
        English documents for Spanish, and keyword search then used the wrong rules."""
        import re

        from rag_api.services.ai import (
            SummaryWithLanguage,
            generate_summary_with_language,
        )

        assert list(SummaryWithLanguage.model_fields) == ["language", "summary"]

        structured_model = MagicMock()
        structured_model.ainvoke = AsyncMock()
        model = MagicMock()
        model.with_structured_output.return_value = structured_model
        await generate_summary_with_language(text="Content.", model=model)

        seen = str(structured_model.ainvoke.call_args.args[0][0].content)
        seen += str(SummaryWithLanguage.model_json_schema())
        assert not re.search(r"""['"(](es|en|pt)['")]""", seen)
