# Benchmark

A larger and harder test set than `tests/evaluation`: 80 documents of an invented applied
machine learning company, written so that many of them look alike.

| Part | Count | What it tests |
|---|---|---|
| Questions with an answer | 130 | Everyday wording, codes, old and new versions, look-alike documents, facts spread over several documents, and 10 in Spanish |
| Questions without an answer | 40 | A fact that is nearly there, or a question that assumes something false |
| Conversations | 15 | Follow-up questions |

Every answer has the exact quotes that support it. Half of the questions are marked `tune` and
half `held_out`: choose settings on the first half and report results on the second.

```bash
uv run python scripts/check_benchmark.py          # free
uv run python scripts/seed_database.py benchmark  # about 5 cents
uv run python scripts/benchmark_retrieval.py      # well under a cent
uv run python scripts/benchmark_answers.py --out answers.json  # about 80 cents
```

`results-2026-12.json` lists the questions each measured setup got wrong.
[docs/developers/decisions.md](../../docs/developers/decisions.md) explains the setups and what was decided.

The company, its people, its models and all figures are fictional.
