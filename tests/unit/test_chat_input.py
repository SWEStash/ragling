"""Messages that say nothing, and titles that cannot be written."""

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", ["", "  \n", [], [{"content": " "}]])
async def test_an_empty_message_is_refused(value):
    from pydantic import ValidationError

    from rag_api.models.chat import CreateResponseRequest

    with pytest.raises(ValidationError, match="input must not be empty"):
        CreateResponseRequest(input=value)


async def test_title_is_the_models(mock_chat_model):
    from rag_api.services.ai import generate_title

    model = GenericFakeChatModel(messages=iter([AIMessage(" Days off ")]))
    assert await generate_title("How do I ask for a day off?", model) == "Days off"


@pytest.mark.parametrize("reply", [AIMessage(""), RuntimeError("content_filter")])
async def test_a_question_is_answered_even_without_a_title(mock_chat_model, reply):
    from rag_api.services.ai import generate_title

    class Model:
        async def ainvoke(self, messages):
            if isinstance(reply, Exception):
                raise reply
            return reply

    assert await generate_title("How do I  ask?\n" + "x" * 99, Model()) == (
        "How do I ask? " + "x" * 35 + "…"
    )
