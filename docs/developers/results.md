# Results

How good the answers are, what they cost and which model to choose. How to run these tests is in
[evaluation](evaluation.md), and why Ragling works the way it does in [decisions](decisions.md).

**In short:** `gpt-6-luna`, the model of `.env.example`, gives better answers than GPT-5 mini did at
about a quarter of the cost, and is as good as `gpt-6.1-terra` at about an eighth.

## Quality of the answers

The same questions and the same judge, `gpt-6.1-terra`, for the three. Scores go from 0 to 1
([what each one means](evaluation.md#what-run-eval-does)). `gpt-6-luna` does the small jobs in both
GPT-6 columns, and GPT-5 nano in the other.

30 questions about the sample documents:

| Metric | GPT-5 mini | `gpt-6-luna` (default) | `gpt-6.1-terra` |
|---|---|---|---|
| Faithfulness: says only what the documents say | 0.78 | **0.88** | 0.89 |
| Answer correctness: agrees with the reference | 0.78 | **0.84** | 0.86 |
| Answer relevancy: addresses the question | 0.66 | **0.71** | 0.71 |
| Context recall: the needed text was found | 0.99 | 0.99 | 0.99 |
| Context precision: the useful text came first | 0.87 | 0.91 | 0.90 |

20 conversations, 76 messages:

| Metric | GPT-5 mini | `gpt-6-luna` (default) | `gpt-6.1-terra` |
|---|---|---|---|
| Faithfulness per message | 0.92 | **0.97** | 0.97 |
| Answer relevancy per message | 0.48 | 0.51 | 0.51 |
| Topic adherence | 0.97 | 0.97 | 0.94 |
| Conversation quality | 0.95 | 0.95 | 0.95 |

Bold marks where `gpt-6-luna` beats GPT-5 mini by more than chance explains, comparing question by
question:

| Metric | Difference, 95% range |
|---|---|
| Faithfulness | +0.04 to +0.18 |
| Answer correctness | +0.01 to +0.13 |
| Answer relevancy | +0.02 to +0.10. Another run of `gpt-6-luna` showed no clear gain |
| Context precision | −0.01 to +0.10 |
| Faithfulness per message | +0.02 to +0.08 |
| Answer relevancy per message | 0.00 to +0.05 |

## Cost and response time

With the sample documents and list prices, without the discount for cached input:

| | GPT-5 mini and nano | `gpt-6-luna` (default) | `gpt-6.1-terra` |
|---|---|---|---|
| 1,000 new questions | $1.93, 7 s each | **$0.70, 6 s each** | $5.47, 7 s each |
| 1,000 follow-up questions | $2.24 | $0.86 | $7.05 |
| 1,000 greetings | $0.12 | $0.19 | $0.20 |
| 1,000 documents indexed | $0.57 | $0.27 | $0.27 |

GPT-5 had low reasoning here and the others their default. With the default for both, on the
benchmark, 1,000 new questions cost $2.89 with GPT-5 and $0.73 with `gpt-6-luna`.

## Harder questions

The [benchmark](../../tests/benchmark/README.md) has 80 documents that look alike. Each answer is
marked right or wrong by `gpt-6.1-terra`. Two numbers are two runs:

| Right answers | GPT-5 mini | `gpt-6-luna` (default) | `gpt-6.1-terra` |
|---|---|---|---|
| Questions with an answer (130) | 117, 120 | 121, 120 | 119 |
| Questions the documents do not answer (40) | 37, 39 | 39, 40 | 39 |
| Conversation messages (74) | 71 | 74 | not run |

These differences are within the variation between runs. **Search sets the limit:** all the needed
text is found for about 91% of the questions, and the three models get nearly all of those right.
The rest are worded very differently from the document, or need facts from several.

On the samples, `gpt-6-luna` accepted or refused the 59 test requests correctly, and admitted 19 of
20 times that the documents lacked the answer. Read by hand, the other answer was also good.

## Read them with care

- All the documents are fictional and were written with AI assistance, like the questions.
  [Measure with your own](evaluation.md#evaluating-on-your-own-documents).
- With 30 questions, only large differences show.
- The judge is a GPT-6 model and could prefer answers like its own. It also marks down correct
  calculations, because the result is not in the documents.
- `gpt-6-luna` writes shorter answers, with fewer statements that can be wrong.
- The GPT-5 answers judged for quality are from an earlier version, with 12 chunks of 512 tokens,
  no citations and low reasoning. With GPT-5, moving to smaller chunks did not raise these scores.
- **0.6.0 took about one English document in ten for another language**, with `gpt-6-luna`. The
  `gpt-6.1-terra` column and the conversations with GPT-6 were measured with that mistake, and the
  other `gpt-6-luna` scores with 0.6.1, which fixes it. On the benchmark, all the needed text was found
  for 86.9% and 88.5% of the questions with the mistake, and for 89.2% to 90.8% without it.

The questions that each run got wrong are in
[`results-2026-12.json`](../../tests/benchmark/results-2026-12.json). They are marked there by the
grader of each date.
