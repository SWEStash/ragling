"""
Weekly production feedback loop — review low-scoring traces and promote to golden dataset.

Queries Langfuse for traces from the past 7 days with negative user feedback
(score = 0 / thumbs down) and optionally promotes selected traces to the
"rag-eval-golden" Langfuse dataset for regression testing.

Usage:
    uv run python scripts/review_low_scoring_traces.py
    uv run python scripts/review_low_scoring_traces.py --days 14
    uv run python scripts/review_low_scoring_traces.py --no-promote   # report only

Prerequisites:
    - Langfuse credentials in .env
    - User feedback must be collected via the /v1/feedback endpoint
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

_DATASET_NAME = "rag-eval-golden"


def _format_report(traces: list[dict]) -> str:
    lines = []
    lines.append(f"# Low-Scoring Trace Review — {datetime.now(timezone.utc).date()}\n")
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

    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    print(f"Fetching traces with negative feedback since {cutoff.date()} ({days} days)...")

    # Fetch traces via Langfuse SDK (paginated)
    low_traces = []
    page = 1
    while True:
        result = client.get_traces(
            from_timestamp=cutoff,
            limit=50,
            page=page,
        )
        if not result.data:
            break
        for trace in result.data:
            # Filter: trace has at least one score with value = 0 (thumbs down)
            scores = client.get_scores(trace_id=trace.id).data
            negative = [s for s in scores if s.name in ("feedback", "user_feedback") and s.value == 0]
            if not negative:
                continue
            feedback_comment = next((s.comment for s in negative if s.comment), None)
            # Extract input question and output answer from trace
            input_text = ""
            output_text = ""
            if trace.input:
                inp = trace.input
                input_text = inp.get("question") or inp.get("content") or str(inp)
            if trace.output:
                out = trace.output
                output_text = out.get("answer") or out.get("content") or str(out)
            low_traces.append(
                {
                    "id": trace.id,
                    "input": input_text,
                    "output": output_text,
                    "feedback_comment": feedback_comment,
                    "sources": [],
                }
            )
        page += 1
        if len(result.data) < 50:
            break

    if not low_traces:
        print("No traces with negative feedback found in the specified period.")
        return

    report = _format_report(low_traces)
    print(report)

    report_path = REPO_ROOT / "reports" / f"low_scoring_traces_{datetime.now(timezone.utc).date()}.md"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(f"Report saved → {report_path}")

    if not promote:
        return

    print(f"\nFound {len(low_traces)} trace(s). Promote to '{_DATASET_NAME}'?")
    print("Enter comma-separated trace numbers to promote (e.g. 1,3,5) or 'all' or 'none': ", end="")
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
                metadata={"promoted_from_trace": t["id"], "feedback_comment": t["feedback_comment"]},
            )
            promoted += 1
        except Exception as exc:
            print(f"  Failed to promote trace {t['id']}: {exc}")

    client.flush()
    print(f"Promoted {promoted} trace(s) to '{_DATASET_NAME}' dataset.")
    print("Remember to fill in expected_output.answer for the promoted items in the Langfuse UI.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review low-scoring production traces.")
    parser.add_argument("--days", type=int, default=7, help="Look back N days (default: 7)")
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help="Only print the report; skip the promotion prompt.",
    )
    args = parser.parse_args()
    main(days=args.days, promote=not args.no_promote)
