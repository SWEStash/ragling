import asyncio

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph

from scripts.measure_cost import cost
from scripts.usage import record_usage

pytestmark = pytest.mark.unit


def _model(*usages):
    return GenericFakeChatModel(
        # A list, because parallel calls run in threads and cannot share a generator.
        messages=iter(
            [
                AIMessage(
                    "ok",
                    usage_metadata=u
                    and {
                        "input_tokens": u[0],
                        "output_tokens": u[1],
                        "total_tokens": sum(u),
                    },
                )
                for u in usages
            ]
        )
    )


async def test_usage_is_split_by_graph_node():
    model = _model((10, 1), (100, 20))

    async def call(state):
        return {"messages": [await model.ainvoke("hi")]}

    graph = StateGraph(MessagesState)
    graph.add_node("route", call)
    graph.add_node("generate", call)
    graph.add_edge(START, "route")
    graph.add_edge("route", "generate")
    with record_usage() as usage:
        await graph.compile().ainvoke({"messages": []})

    rows = {r["step"]: (r["calls"], r["input"], r["output"]) for r in usage.as_rows()}
    assert rows == {"route": (1, 10, 1), "generate": (1, 100, 20)}


async def test_parallel_calls_are_added_and_later_ones_ignored():
    model = _model((1, 1), (2, 2), (50, 50))
    with record_usage() as usage:
        await asyncio.gather(model.ainvoke("a"), model.ainvoke("b"))
    await model.ainvoke("outside")
    (row,) = usage.as_rows()
    assert (row["step"], row["calls"], row["input"]) == ("indexing", 2, 3)


async def test_missing_usage_is_an_error_not_a_zero():
    with record_usage(), pytest.raises(RuntimeError, match="no token usage"):
        await _model(None).ainvoke("a")


def test_cost_needs_a_price_for_every_model():
    rows = [{"model": "big", "input": 1_000_000, "output": 500_000}]
    assert cost(rows, {"big": (2.0, 8.0)}) == 6.0
    assert cost(rows, {}) is None
