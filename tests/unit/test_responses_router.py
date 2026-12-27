"""
Unit tests for rag_api/routers/responses.py pure functions and SSE generator.

Covers:
- _sse_event: frame formatting
- _build_response_object: field mapping
- _stream_v2_events: event order, delta accumulation
"""

import json
import time
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# TestSseEvent
# ---------------------------------------------------------------------------


class TestSseEvent:
    def test_single_line_data_format(self):
        from rag_api.routers.responses import _sse_event

        frame = _sse_event("test.event", {"key": "value"})
        assert frame.startswith("event: test.event\n")
        assert "data:" in frame
        assert frame.endswith("\n\n")

    def test_data_is_valid_json(self):
        from rag_api.routers.responses import _sse_event

        data = {"type": "response.done", "id": "abc"}
        frame = _sse_event("response.done", data)
        # Extract the data line(s) and parse
        data_lines = [
            line[len("data: ") :]
            for line in frame.splitlines()
            if line.startswith("data: ")
        ]
        parsed = json.loads("".join(data_lines))
        assert parsed == data

    def test_event_name_appears_first(self):
        from rag_api.routers.responses import _sse_event

        frame = _sse_event("my.event", {})
        assert frame.index("event: my.event") < frame.index("data:")

    def test_empty_data_dict_valid(self):
        from rag_api.routers.responses import _sse_event

        frame = _sse_event("x", {})
        assert "data:" in frame


# ---------------------------------------------------------------------------
# TestBuildResponseObject
# ---------------------------------------------------------------------------


class TestBuildResponseObject:
    def _make_session(self, thread_id=None, title="Test"):
        session = MagicMock()
        session.thread_id = thread_id or str(uuid4())
        session.title = title
        return session

    def test_field_mapping(self):
        from rag_api.routers.responses import _build_response_object

        session = self._make_session()
        msg_id = "msg-abc"
        text = "response text"
        sources = []
        trace_id = "trace-xyz"

        obj = _build_response_object(session, msg_id, text, sources, trace_id)

        assert obj.id == msg_id
        assert obj.output_text == text
        assert obj.conversation_id == session.thread_id
        assert obj.title == session.title
        assert obj.trace_id == trace_id

    def test_output_contains_assistant_item(self):
        from rag_api.routers.responses import _build_response_object

        session = self._make_session()
        obj = _build_response_object(session, "id-1", "text", [], None)
        assert len(obj.output) == 1
        assert obj.output[0].role == "assistant"

    def test_sources_preserved(self):
        from rag_api.routers.responses import _build_response_object

        session = self._make_session()
        sources = [{"number": 1, "url": "http://example.com/a"}, {"number": 2}]
        obj = _build_response_object(session, "id-2", "t", sources, None)
        assert len(obj.sources) == 2

    def test_none_trace_id_allowed(self):
        from rag_api.routers.responses import _build_response_object

        session = self._make_session()
        obj = _build_response_object(session, "id-3", "t", [], None)
        assert obj.trace_id is None

    def test_created_at_is_recent_unix_timestamp(self):
        from rag_api.routers.responses import _build_response_object

        session = self._make_session()
        before = int(time.time())
        obj = _build_response_object(session, "id-4", "t", [], None)
        after = int(time.time())
        assert before <= obj.created_at <= after + 1


# ---------------------------------------------------------------------------
# TestStreamV2Events
# ---------------------------------------------------------------------------


class TestStreamV2Events:
    """SSE framing only.

    The router no longer knows how the graph produces an answer: it consumes
    ChatSession.stream_answer, which yields (text, message_id) pairs. Node
    filtering and the no-tokens fallback are covered by TestStreamAnswer in
    tests/unit/test_graph_nodes.py, next to the graph that owns them.
    """

    def _make_session(self, pairs=None, error=None):
        """Build a ChatSession mock whose stream_answer yields the given pairs."""
        session = MagicMock()
        session.thread_id = str(uuid4())
        session.title = "Stream test"

        async def _stream_answer(message, run_id=None):
            if error is not None:
                raise error
            for text, message_id in pairs or []:
                yield text, message_id

        session.stream_answer = _stream_answer
        session.get_last_trace_id = MagicMock(return_value=None)
        session.get_sources = AsyncMock(return_value=[])
        return session

    async def _collect_events(self, session, message="hola"):
        from rag_api.routers.responses import _stream_v2_events

        events = []
        async for frame in _stream_v2_events(session, message):
            lines = frame.strip().splitlines()
            event_name = lines[0].replace("event: ", "")
            data_str = "".join(line.replace("data: ", "") for line in lines[1:])
            events.append((event_name, json.loads(data_str)))
        return events

    async def test_emits_events_in_correct_order(self):
        session = self._make_session([("Hello", "msg-s1"), (" world", "msg-s1")])
        events = await self._collect_events(session)

        names = [e[0] for e in events]
        assert names[0] == "response.created"
        assert names[1] == "response.output_item.added"
        assert "response.text.delta" in names
        assert names[-2] == "response.text.done"
        assert names[-1] == "response.done"

    async def test_response_created_has_correct_fields(self):
        session = self._make_session([])
        events = await self._collect_events(session)

        created_data = events[0][1]
        assert created_data["response"]["status"] == "in_progress"
        assert created_data["response"]["conversation_id"] == session.thread_id

    async def test_text_delta_events_accumulate(self):
        session = self._make_session([("Hello", "msg-acc"), (" world", "msg-acc")])
        events = await self._collect_events(session)

        deltas = [d["delta"] for n, d in events if n == "response.text.delta"]
        assert "".join(deltas) == "Hello world"

    async def test_item_id_comes_from_first_pair(self):
        session = self._make_session([("a", "msg-first"), ("b", "msg-first")])
        events = await self._collect_events(session)

        done = next(d for n, d in events if n == "response.text.done")
        assert done["item_id"] == "msg-first"

    async def test_response_done_contains_full_object(self):
        session = self._make_session([("full text", "msg-done")])
        events = await self._collect_events(session)

        done_event = next(d for n, d in events if n == "response.done")
        assert done_event["response"]["output_text"] == "full text"

    async def test_no_delta_events_when_answer_is_empty(self):
        """stream_answer yielding nothing must still produce a well-formed tail."""
        session = self._make_session([])
        events = await self._collect_events(session)

        assert [n for n, _ in events if n == "response.text.delta"] == []
        done = next(d for n, d in events if n == "response.text.done")
        assert done["text"] == ""
        final = next(d for n, d in events if n == "response.done")
        assert final["response"]["output_text"] == ""

    async def test_error_event_when_stream_fails(self):
        session = self._make_session(error=RuntimeError("graph failed"))
        events = await self._collect_events(session)

        assert events[-1][0] == "response.error"
        # The cause may name hosts or hold SQL: it belongs in the log only.
        assert events[-1][1]["error"]
        assert "graph failed" not in events[-1][1]["error"]
        assert [n for n, _ in events if n == "response.done"] == []

    async def test_canned_answer_streams_as_single_delta(self):
        """A refusal arrives as one pair and must reach the client intact:
        some render text only from response.text.delta."""
        session = self._make_session([("Solo respondo preguntas.", "refusal-abc")])
        events = await self._collect_events(session)

        deltas = [d["delta"] for n, d in events if n == "response.text.delta"]
        assert deltas == ["Solo respondo preguntas."]
        final = next(d for n, d in events if n == "response.done")
        assert final["response"]["id"] == "refusal-abc"
