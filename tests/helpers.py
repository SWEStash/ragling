"""
Shared test helpers for integration tests.

These helper functions set up LangGraph mock responses using the new
router-based architecture (route_query → respond_casual / generate / retrieve).
"""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from langchain_core.messages import AIMessage

from rag_api.models.chat import RouteDecision, RouterOutput


def _make_direct_response(content: str = "Hello! How can I help you?"):
    """Create an AIMessage with no tool calls (direct answer)."""
    return AIMessage(content=content, id=f"msg-{uuid4()}")


def _make_router_output(
    decision: RouteDecision = RouteDecision.CASUAL,
    reasoning: str = "test",
    retrieval_query: str | None = None,
):
    """Create a RouterOutput for mocking the route_query node."""
    return RouterOutput(
        decision=decision,
        reasoning=reasoning,
        retrieval_query=retrieval_query,
    )


def _setup_casual_path(
    mock_router_model,
    response_content="Hello! How can I help you?",
):
    """Configure mocks for the casual response path (router → respond_casual → END)."""
    router_output = _make_router_output(RouteDecision.CASUAL)
    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=router_output
    )
    casual_response = _make_direct_response(response_content)
    mock_router_model.ainvoke = AsyncMock(return_value=casual_response)
    return casual_response


def _setup_blocked_path(mock_router_model, detected_language="es"):
    """Configure mocks for the refusal path (router -> respond_blocked -> END).

    Deliberately configures no chat-model ainvoke: the refusal is canned, so any
    LLM call from this path is a regression and the assert_not_called checks in
    TestBlockedPath must catch it.
    """
    router_output = RouterOutput(
        decision=RouteDecision.BLOCKED,
        reasoning="out of charter",
        detected_language=detected_language,
    )
    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=router_output
    )
    return router_output


def _setup_sufficient_path(
    mock_router_model,
    mock_chat_model,
    final_answer="Answer from the context.",
):
    """Configure mocks for the sufficient path (router → generate → END, no retrieval)."""
    router_output = _make_router_output(RouteDecision.SUFFICIENT)
    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=router_output
    )
    final_msg = _make_direct_response(final_answer)
    mock_chat_model.ainvoke = AsyncMock(return_value=final_msg)
    return final_msg


def _setup_retrieval_path(
    mock_router_model,
    mock_chat_model,
    query="neural networks",
    final_answer="According to the documents...",
):
    """Configure mocks for the retrieval path (router → dense+sparse → rank_filter → generate → END)."""
    router_output = _make_router_output(
        RouteDecision.RETRIEVE,
        reasoning="needs retrieval",
        retrieval_query=query,
    )
    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=router_output
    )
    final_msg = _make_direct_response(final_answer)
    mock_chat_model.ainvoke = AsyncMock(return_value=final_msg)
    return final_msg


def _setup_sequenced_responses(
    mock_router_model,
    mock_chat_model,
    turns: list[dict],
):
    """
    Configure mocks for multi-turn conversations.

    Each entry in *turns* is a dict:
      - "type": "casual" | "sufficient" | "retrieval"
      - "content": str (final answer content)
      - "query": str (only for retrieval, the retrieval query)

    Router structured output side_effects and model ainvoke side_effects
    are set to return the correct response for each sequential call.
    """
    router_responses = []
    casual_responses = []
    generate_responses = []

    for turn in turns:
        if turn["type"] == "casual":
            router_responses.append(
                _make_router_output(RouteDecision.CASUAL)
            )
            casual_responses.append(_make_direct_response(turn["content"]))
        elif turn["type"] == "sufficient":
            router_responses.append(
                _make_router_output(RouteDecision.SUFFICIENT)
            )
            generate_responses.append(_make_direct_response(turn["content"]))
        elif turn["type"] == "retrieval":
            router_responses.append(
                _make_router_output(
                    RouteDecision.RETRIEVE,
                    reasoning="needs retrieval",
                    retrieval_query=turn.get("query", "networks"),
                )
            )
            generate_responses.append(_make_direct_response(turn["content"]))

    mock_router_model.with_structured_output.return_value.ainvoke = AsyncMock(
        side_effect=router_responses
    )
    if casual_responses:
        mock_router_model.ainvoke = AsyncMock(side_effect=casual_responses)
    if generate_responses:
        mock_chat_model.ainvoke = AsyncMock(side_effect=generate_responses)
