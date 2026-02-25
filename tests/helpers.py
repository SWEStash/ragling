"""
Shared test helpers for integration tests.

These helper functions set up LangGraph mock responses and are used across
multiple integration test files to avoid duplication.
"""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from langchain_core.messages import AIMessage


def _make_tool_call_response(query: str = "neural networks", call_id: str = None):
    """Create an AIMessage with a tool_calls entry for the retrieve tool."""
    if call_id is None:
        call_id = f"call_{uuid4().hex[:8]}"
    return AIMessage(
        content="",
        id=f"msg-{uuid4()}",
        tool_calls=[
            {
                "name": "retrieve",
                "args": {"query": query},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def _make_direct_response(content: str = "Hello! How can I help you?"):
    """Create an AIMessage with no tool calls (direct answer)."""
    return AIMessage(content=content, id=f"msg-{uuid4()}")


def _setup_direct_answer(mock_chat_model, content="Direct answer."):
    """Configure mocks so the LLM answers directly (no tool call)."""
    direct_msg = _make_direct_response(content)
    model_with_tools = AsyncMock()
    model_with_tools.ainvoke = AsyncMock(return_value=direct_msg)
    mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
    return direct_msg


def _setup_retrieval_path(
    mock_chat_model,
    query="neural networks",
    final_answer="According to the documents...",
):
    """Configure mocks so the LLM calls retrieve, then generate answers."""
    tool_call_msg = _make_tool_call_response(query=query)
    final_msg = _make_direct_response(final_answer)

    model_with_tools = AsyncMock()
    model_with_tools.ainvoke = AsyncMock(return_value=tool_call_msg)
    mock_chat_model.bind_tools = MagicMock(return_value=model_with_tools)
    mock_chat_model.ainvoke = AsyncMock(return_value=final_msg)
    return tool_call_msg, final_msg
