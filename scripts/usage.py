"""Record how many tokens each step uses."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import register_configure_hook

_FIELDS = ("calls", "input", "cached", "output")


class UsageRecorder(BaseCallbackHandler):
    """Tokens by (graph node, or the default step; configured model name)."""

    def __init__(self, default_step: str = "indexing") -> None:
        self.default_step = default_step
        self.totals: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self._runs: dict[UUID, tuple[str, str]] = {}

    def on_chat_model_start(
        self, serialized, messages, *, run_id: UUID, metadata=None, **kwargs: Any
    ) -> None:
        metadata = metadata or {}
        step = metadata.get("langgraph_node", self.default_step)
        self._runs[run_id] = (step, metadata.get("ls_model_name", "unknown"))

    def on_llm_end(self, response, *, run_id: UUID, **kwargs: Any) -> None:
        key = self._runs.pop(run_id, (self.default_step, "unknown"))
        usage = getattr(response.generations[0][0].message, "usage_metadata", None)
        if usage is None:
            raise RuntimeError(f"The provider reported no token usage for {key}")
        self.totals[key].update(
            calls=1,
            input=usage["input_tokens"],
            cached=(usage.get("input_token_details") or {}).get("cache_read", 0),
            output=usage["output_tokens"],
        )

    # Without this LangChain only logs the error above, and totals come out low.
    raise_error = True

    def as_rows(self) -> list[dict]:
        return [
            {"step": step, "model": model, **{f: count[f] for f in _FIELDS}}
            for (step, model), count in sorted(self.totals.items())
        ]


_recorder: ContextVar[UsageRecorder | None] = ContextVar("usage", default=None)
register_configure_hook(_recorder, inheritable=True)


@contextmanager
def record_usage(default_step: str = "indexing"):
    recorder = UsageRecorder(default_step)
    token = _recorder.set(recorder)
    try:
        yield recorder
    finally:
        _recorder.reset(token)
