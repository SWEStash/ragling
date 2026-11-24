"""
Weekly production feedback loop — review low-scoring traces and promote to golden dataset.

Queries Langfuse for "user-feedback" scores from the past 7 days with a negative
value (score = 0 / thumbs down) and optionally promotes the corresponding traces
to the "rag-eval-golden" Langfuse dataset for regression testing.

Reads through the Langfuse v4 APIs: Scores API v3 (``api.scores_v3``) to find the
thumbs-down, then Observations API v2 (``api.observations``) to pull the question
and answer off each trace's ROOT observation. Under the v4 observations-first data
model, input/output live on the observation, not on the trace.

Usage:
    uv run python scripts/review_low_scoring_traces.py
    uv run python scripts/review_low_scoring_traces.py --days 14
    uv run python scripts/review_low_scoring_traces.py --no-promote   # report only

Prerequisites:
    - Langfuse credentials in .env
    - User feedback must be collected via the /api/v1/feedback endpoint
    - Langfuse Cloud, or a self-hosted server on v4 (the v3 Scores and v2
      Observations endpoints used here are not served by a v3 server)
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

_DATASET_NAME = "rag-eval-golden"
# Score name written by rag_api/services/feedback.py::LangfuseBackend.post_score.
_FEEDBACK_SCORE_NAME = "user-feedback"
_PAGE_SIZE = 50


def _format_report(traces: list[dict]) -> str:
    lines = []
    lines.append(f"# Low-Scoring Trace Review — {datetime.now(UTC).date()}\n")
    lines.append(f"Total traces with negative feedback: {len(traces)}\n")
    for i, t in enumerate(traces, 1):
        lines.append(f"---\n## Trace {i}: `{t['id']}`\n")
        lines.append(f"**Question:** {t.get('input', '')}\n")
        lines.append(f"**Answer:** {t.get('output', '')}\n")
        if t.get("feedback_comment"):
            lines.append(f"**Feedback comment:** {t['feedback_comment']}\n")
        sources = t.get("sources", [])
        if sources:
            lines.append("**Retrieved sources:**\n")
            for src in sources[:5]:
                lines.append(f"  - {src}\n")
        lines.append("")
    return "\n".join(lines)


def _fetch_negative_feedback(client, cutoff: datetime) -> dict[str, str | None]:
    """Return {trace_id: first non-empty feedback comment} for thumbs-down scores.

    Uses the Scores API v3 (``/api/public/v3/scores``), which is cursor-paginated
    and returns a polymorphic ``value``. Filtering happens server-side on name and
    value range, so there is no need to walk every trace in the period.
    """
    negative_by_trace: dict[str, str | None] = {}
    cursor: str | None = None
    while True:
        result = client.api.scores_v3.get_many_v3(
            name=_FEEDBACK_SCORE_NAME,
            value_min=0,
            value_max=0,
            from_timestamp=cutoff,
            fields="subject,details",
            limit=_PAGE_SIZE,
            cursor=cursor,
        )
        for score in result.data:
            subject = getattr(score, "subject", None)
            # Feedback is posted with trace_id only, so the subject is a trace.
            if subject is None or getattr(subject, "kind", None) != "trace":
                continue
            trace_id = subject.id
            comment = getattr(score, "comment", None)
            if trace_id not in negative_by_trace or (
                comment and not negative_by_trace[trace_id]
            ):
                negative_by_trace[trace_id] = comment
        cursor = result.meta.cursor
        if not cursor:
            break
    return negative_by_trace


def _build_trace_record(client, trace_id: str, comment: str | None) -> dict:
    """Pull the question/answer off a trace's ROOT observation (Observations API v2).

    v4 is observations-first: trace-level input/output is deprecated, so the
    overall question and answer are read from the root observation instead.
    """
    input_text = ""
    output_text = ""
    try:
        observations = client.api.observations.get_many(
            trace_id=trace_id,
            is_root_observation=True,
            fields="core,basic,io",
            limit=1,
        )
        root = observations.data[0] if observations.data else None
    except Exception as exc:
        print(f"  Failed to fetch root observation for trace {trace_id}: {exc}")
        root = None

    if root is not None:
        input_text = _extract_text(root.input, "question")
        output_text = _extract_text(root.output, "answer")

    return {
        "id": trace_id,
        "input": input_text,
        "output": output_text,
        "feedback_comment": comment,
        "sources": [],
    }


def _extract_text(payload, preferred_key: str) -> str:
    """Best-effort flattening of an observation input/output payload to text."""
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        for key in (preferred_key, "content", "input", "output", "text"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
        # LangGraph state: {"messages": [...]} — take the last message's content.
        messages = payload.get("messages")
        if isinstance(messages, list) and messages:
            return _extract_text(messages[-1], preferred_key)
    if isinstance(payload, list) and payload:
        return _extract_text(payload[-1], preferred_key)
    return str(payload)


def main(days: int, promote: bool) -> None:
    from rag_api.config import Settings

    settings = Settings()

    pub_key = settings.LANGFUSE_PUBLIC_KEY
    secret_key = settings.LANGFUSE_SECRET_KEY
    if (
        not pub_key
        or pub_key == "test-public-key"
        or not secret_key
        or secret_key == "test-secret-key"
    ):
        print("ERROR: Real Langfuse credentials required in .env")
        sys.exit(1)

    try:
        from langfuse import Langfuse
    except ImportError:
        print("ERROR: langfuse not installed. Run: uv sync --group dev")
        sys.exit(1)

    client = Langfuse(
        public_key=pub_key,
        secret_key=secret_key,
        host=str(settings.LANGFUSE_HOST),
    )

    cutoff = datetime.now(UTC) - timedelta(days=days)
    print(
        f"Fetching '{_FEEDBACK_SCORE_NAME}' scores with value 0 "
        f"since {cutoff.date()} ({days} days)..."
    )

    negative_by_trace = _fetch_negative_feedback(client, cutoff)
    if not negative_by_trace:
        print("No traces with negative feedback found in the specified period.")
        return

    print(f"Found {len(negative_by_trace)} trace(s); fetching root observations...")
    low_traces = [
        _build_trace_record(client, trace_id, comment)
        for trace_id, comment in negative_by_trace.items()
    ]

    report = _format_report(low_traces)
    print(report)

    report_path = (
        REPO_ROOT / "reports" / f"low_scoring_traces_{datetime.now(UTC).date()}.md"
    )
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(f"Report saved → {report_path}")

    if not promote:
        return

    print(f"\nFound {len(low_traces)} trace(s). Promote to '{_DATASET_NAME}'?")
    print(
        "Enter comma-separated trace numbers to promote (e.g. 1,3,5) or 'all' or 'none': ",
        end="",
    )
    try:
        answer = input().strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.")
        return

    if answer == "none" or not answer:
        print("No traces promoted.")
        return

    if answer == "all":
        to_promote = list(range(len(low_traces)))
    else:
        try:
            to_promote = [int(x.strip()) - 1 for x in answer.split(",")]
        except ValueError:
            print("Invalid input. No traces promoted.")
            return

    promoted = 0
    for idx in to_promote:
        if idx < 0 or idx >= len(low_traces):
            continue
        t = low_traces[idx]
        if not t["input"]:
            continue
        try:
            client.create_dataset_item(
                dataset_name=_DATASET_NAME,
                input={"question": t["input"]},
                expected_output={"answer": ""},  # to be filled manually after review
                metadata={
                    "promoted_from_trace": t["id"],
                    "feedback_comment": t["feedback_comment"],
                },
            )
            promoted += 1
        except Exception as exc:
            print(f"  Failed to promote trace {t['id']}: {exc}")

    client.flush()
    print(f"Promoted {promoted} trace(s) to '{_DATASET_NAME}' dataset.")
    print(
        "Remember to fill in expected_output.answer for the promoted items in the Langfuse UI."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Review low-scoring production traces."
    )
    parser.add_argument(
        "--days", type=int, default=7, help="Look back N days (default: 7)"
    )
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help="Only print the report; skip the promotion prompt.",
    )
    args = parser.parse_args()
    main(days=args.days, promote=not args.no_promote)
