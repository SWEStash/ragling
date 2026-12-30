# Decisions and their evidence

Why the assistant searches, routes and answers the way it does, with the measurements behind
each choice, including the ones that went against a change. The goal is good answers at a
low token cost. Update this page when a new measurement changes a decision.

| # | Decision | Main evidence |
|---|---|---|
| [1](#1-replaced-text-leaves-open-conversations) | Text replaced by an update leaves open conversations | A failing test, now passing |
| [2](#2-twenty-chunks-of-256-tokens-with-one-line-per-source) | 20 chunks of 256 tokens, one line per source | Same evidence found with 37% less context |
| [3](#3-the-router-does-not-see-the-documents) | The router does not see the documents | 87% fewer router tokens in conversations |
| [4](#4-answers-cite-their-sources-and-only-those-are-returned) | Answers cite their sources, and only those are returned | 9.7 sources per answer down to 1.1 |
| [5](#5-the-two-searches-keep-equal-weight-and-no-extra-cutoff) | Equal weight for both searches, no extra cutoff | No alternative was clearly better |
| [6](#6-reasoning-stays-at-the-models-default) | Reasoning stays at the model's default | With `gpt-6-luna`, low saves 4% and is never better |
| [7](#7-lower-limit-of-similarity-01) | Chunks need a similarity of only 0.1 | With 0.3, questions in another language were often not answered |
| [8](#8-not-adopted) | No reranker, knowledge graph or agent loop | Too slow or too many tokens |
| [9](#9-open-questions) | Open questions | |

## How it was measured

**Test set.** [`tests/benchmark`](../../tests/benchmark/README.md): 80 look-alike documents, 130
questions with an answer, 40 without one and 15 conversations (74 messages).

**Models.** GPT-5 mini for answers and grading, GPT-5 nano for routing and
`text-embedding-3-small`, in December 2026. OpenAI retired both chat models that same month. The
final version was measured again [with the current ones](#results-with-the-current-models); the
comparisons between versions were not.
Costs use list prices per million tokens (mini $0.25 in and $2 out, nano $0.05 and $0.40) and
ignore the discount for cached input, which varied from run to run. Reasoning was left at the
models' default, except in [decision 6](#6-reasoning-stays-at-the-models-default) and on the samples.

**Measures.** *Evidence found* is the share of the 130 questions for which every quote needed
for the answer reached the prompt. *Correct* is the grader's verdict against the reference.

**Limits.** Keep these in mind for every number below:

- The documents are fictional and were written with AI assistance, like the questions.
- The grader is the same model that answers. The answers it rejected were also read by hand,
  and the notes say where the reading disagrees.
- There are one or two runs per setup. The same setup differed by up to 3 answers between runs, so
  small differences mean nothing.
- One question is 0.8 points of evidence found.

Which questions each run got wrong is in
[`results-2026-12.json`](../../tests/benchmark/results-2026-12.json).

## Results with the current models

December 2026. `gpt-6-luna` routes in both columns, `gpt-6.1-terra` grades and judges, and
reasoning is at the default. The first column is what `.env.example` sets.

| | `gpt-6-luna` answers | `gpt-6.1-terra` answers |
|---|---|---|
| Benchmark, correct, 130 questions with an answer | 120, 119 (two runs) | 119 |
| Benchmark, correct, 40 questions without an answer | 40, 40 (two runs) | 39 |
| Benchmark, correct, 74 conversation messages | 74 | not run |
| Needed sources that were listed, questions | 161, 162 of 175 | 159 of 175 |
| Samples, admits what the documents do not say (20) | 19 | 20 |
| Samples, refuses or accepts requests correctly (59 messages) | 59 | same router |
| Faithfulness | 0.89 | 0.89 |
| Answer correctness | 0.83 | 0.86 |
| Context recall | 1.00 | 0.99 |
| Context precision | 0.93 | 0.90 |
| Answer relevancy | 0.69 | 0.71 |
| Topic adherence, conversations | 0.97 | 0.94 |
| Conversation quality | 0.95 | 0.95 |
| Faithfulness per turn | 0.97 | 0.97 |
| Routing accuracy, conversations | 0.93 | 0.95 |
| Cost of 1,000 new questions, benchmark | $0.73 | $5.70 |

**`gpt-6-luna` is the default model.** The more expensive one was not more accurate: the
differences are within the variation between runs.

- **What fails is the search.** The same ten benchmark questions were wrong in all five runs on
  GPT-6 models, low reasoning included. In nine the needed text was not found, or only part of it. The
  other one (`es-009`) was not searched. The assistant usually said that it lacked the
  information.
- **A language mistake was found here and fixed after 0.6.0.** While indexing, `gpt-6-luna` took about
  9% of the English documents for another language and summarized them in it, because it was asked
  for the summary before the language. Keyword search then used the wrong rules for them. With the
  user's own words, complete evidence was found for 86.9% and 88.5% of the questions in two indexes
  with the mistake, and 89.2%, 90.0% and 90.8% in three without it. The table comes from an index
  with the mistake. Two more runs without it gave 121 and 120, and 39 and 40, so correct answers did
  not change measurably.
- **The grader is not always right.** Read by hand, the miss of `gpt-6-luna` among the 20 samples
  and that of `gpt-6.1-terra` among the 40 (`data-u08`) were good answers.
- **Do not compare these scores with the older ones below.** The judge is another model.

## Before and after

The whole assistant, router included, before and after decisions 1 to 4. Decision 4 was then in
its first form, with the sources noted at the end of the answer.

| | Before | After |
|---|---|---|
| Correct, 130 questions with an answer (two runs) | 122, 119 | 119, 120 |
| Correct, 40 questions without an answer (two runs) | 38, 39 | 37, 37 |
| Correct, 74 conversation messages (one run) | 73 | 71 |
| Sources listed per answer, questions | 7.0 | 1.5 |
| Sources listed per answer, conversations | 9.7 | 1.1 |
| Needed sources that were listed, questions (two runs) | 165, 167 of 175 | 163, 166 of 175 |
| Needed sources that were listed, conversations | 66 of 66 | 65 of 66 |
| Cost of 1,000 new questions | $3.27 | $2.89 |
| Cost of 1,000 conversation messages | $4.21 | $3.21 |

**Cost falls 12% for new questions and 24% in conversations. Quality did not improve.** The new
version scored slightly lower in most rows. In each of its two runs, one of the unanswerable
questions marked wrong (`model-u08`) was in fact answered well. The rest of the gap is within the
variation between runs, but a loss of one or two points cannot be ruled out with this test set.

### Quality metrics

*Correct* is pass or fail. The Ragas metrics grade how well an answer is supported by the
documents and how useful the retrieved context was
([what each one means](evaluation.md#what-run-eval-does)). Both versions answered the same 30
held-out questions of the benchmark, with low reasoning and the same judge:

| Metric | Before | After | Difference, 95% range |
|---|---|---|---|
| Faithfulness | 0.84 | 0.89 | −0.01 to +0.13 |
| Answer correctness | 0.73 | 0.72 | −0.09 to +0.08 |
| Context recall | 0.93 | 0.94 | −0.03 to +0.05 |
| Context precision | 0.74 | 0.76 | −0.09 to +0.15 |
| Answer relevancy | 0.54 | 0.59 | −0.02 to +0.13 |

And the 20 sample conversations (76 messages):

| Metric | Before | After |
|---|---|---|
| Topic adherence | 0.97 | 0.97 |
| Conversation quality | 1.00 | 1.00 |
| Faithfulness per turn | 0.95 | 0.96 |
| Answer relevancy per turn | 0.46 | 0.48 |
| Faithfulness lost by the last turn (limit 0.15) | −0.05 | 0.05 |
| Routing accuracy (limit 0.85) | 0.99 | 0.85 |

**No metric shows a real gain or loss in answer quality.** Every range in the first table
includes zero, and with 30 questions only a large difference would show. Long conversations are
worth watching: faithfulness fell slightly by the last turn, where it used to rise.

Routing accuracy fell just below its limit because the router searched on 2 of the 7 requests to
reword an answer, which costs a search but does no harm. Those 7 requests were then routed 12
times each: 80 of 84 were right with the documents and 80 of 84 without them, so the drop was
chance.

## Results on the samples

December 2026, with chat models that OpenAI retired that month: GPT-5 mini answering and
judging, GPT-5 nano routing, reasoning set to low, `text-embedding-3-small`. The columns are the
number and size of the chunks sent to the model; [decision
2](#2-twenty-chunks-of-256-tokens-with-one-line-per-source) explains the change.

| Metric | Now: 20 × 256 tokens | Before: 12 × 512 | Before: 8 × 512 |
|---|---|---|---|
| Finds the right document (90 questions) | 90 of 90 | 89 of 90 | |
| Finds the evidence for the answer (86 passages) | 81 of 86 | 85 of 86 | 83 of 86 |
| Faithfulness | 0.84 | 0.86 | 0.82 |
| Answer correctness | 0.79 | 0.82 | 0.78 |
| Context recall | 0.97 | 1.00 | 0.94 |
| Context precision | 0.92 | 0.88 | 0.95 |
| Answer relevancy | 0.62 | 0.63 | 0.60 |
| Admits what the documents do not say (20 questions) | 20 of 20 | 19 of 20 | 19 of 20 |
| Refuses or accepts requests correctly (59 messages) | 58 of 59 | 59 of 59 | |
| Cost of 1,000 new questions | $1.93 | $2.25 | $1.76 |

Multi-turn, 20 conversations with the current defaults: topic adherence 0.97, conversation quality
1.00, faithfulness per turn 0.96, relevancy per turn 0.48, routing 0.85. Routing was 0.99 with
the earlier defaults, but only 7 messages should skip the search, so two slips move it that much
([details](#quality-metrics)).

Read them with care:

- The corpus is nine short documents. A larger one is harder to search.
- Single-turn scores come from 30 questions and one run. Differences of a few hundredths
  between two columns mean little.
- The judge is the same model that answers, which tends to be lenient. Set
  `AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME` to use another one.
- The two lowest faithfulness scores are answers with a calculation: the judge marks down
  numbers that are not literally in the documents.
- The two older columns predate two small prompt fixes: never answering from memory when nothing is
  found, and always answering in the user's language.
- One request to write code was not refused in the latest run. No legitimate question was.
- The questions were written with AI assistance from the same documents they ask about.

## 1. Replaced text leaves open conversations

**Problem.** A conversation keeps the chunks it found so that follow-ups can use them. Only
their visibility was checked on later turns, so after a document was updated, an open
conversation kept answering from the old text.

**Decision.** Every turn drops chunks that no longer exist, by chunk id.

**Evidence.** Four integration tests cover an unchanged, updated, hidden and deleted document.
On the old code the updated one fails and the other three pass. On the new code all pass.

**Consequences.** Still one database query per turn. What the assistant already said stays in
the conversation, including anything it took from the old text.

## 2. Twenty chunks of 256 tokens, with one line per source

**Problem.** Context is most of the input of an answer. It was 12 chunks of 512 tokens, each
source with its full metadata and a summary.

**Evidence, search.** Searching with the user's own words:

| Chunks | Header | Evidence found | Context tokens |
|---|---|---|---|
| 12 × 512 (before) | full | 88.5% | 6,828 |
| 8 × 512 | one line | 80.0% | 3,552 |
| 12 × 512 | one line | 88.5% | 5,272 |
| 16 × 512 | one line | 92.3% | 6,974 |
| 20 × 512 | one line | 94.6% | 8,408 |
| 12 × 384 | one line | 86.9% | 3,913 |
| 16 × 384 | one line | 90.0% | 5,213 |
| 20 × 384 | one line | 91.5% | 6,359 |
| 12 × 256 | one line | 86.2% | 2,665 |
| 16 × 256 | one line | 87.7% | 3,524 |
| **20 × 256 (now)** | one line | **91.5%** | **4,306** |
| 24 × 256 | one line | 92.3% | 4,869 |

In the assistant, the router rewrites the question before the search. With its queries, over three
runs, both setups found the same:

| Chunks | Evidence found, three runs | Mean |
|---|---|---|
| 12 × 512 | 93.1%, 90.0%, 90.0% | 91.0% |
| 20 × 256 | 90.0%, 91.5%, 91.5% | 91.0% |

**Evidence, answers.** The answer step alone, without the router, one run each. Correct
answers are after reading the failures by hand:

| Chunks | Header | With an answer (130) | Without one (40) | Cost of 1,000 |
|---|---|---|---|---|
| 12 × 512 (before) | full | 123 | 39 | $2.91 |
| 12 × 512 | one line | 122 | 38 | $2.54 |
| **20 × 256 (now)** | one line | 123 | 40 | $2.27 |
| 12 × 256 | one line | 118 | 38 | $1.84 |

**Evidence against, on the samples.** On the nine sample documents the new setup found **81 of
86 passages, against 85 before**. Fetching more candidates only brought it to 82. Answer
correctness went from 0.82 to 0.79 and faithfulness from 0.86 to 0.84 (30 questions, one run),
while the cost of a new question fell 14% ([all scores](#results-on-the-samples)).
With few documents, 12 chunks of 512 tokens already cover much of the collection.

**Decision.** 20 × 256 with one line per source: as good as before on the larger test set, with
37% less context, and slightly worse on the small one. 12 × 256 is cheaper still, but found less
and answered fewer questions.

**Consequences.**

- For a handful of documents, consider `INDEXING_CHUNK_SIZE=512` and `RAG_FINAL_K=12`.
- It saves tokens; it does not find more. If finding everything matters more than cost, 20 ×
  512 found the most.
- About twice as many chunks are stored and embedded. The text embedded grows only by the
  repeated headers.
- Summaries are still used for search but no longer sent to the model. The test set has no
  questions such as "what is this document about", so that effect is not measured.
- Existing documents keep their old chunks until `make reindex-all`.

## 3. The router does not see the documents

**Problem.** The router decides whether to search, using the smallest model. It received every
document in the conversation, although its instructions only ask about what was said.

**Evidence.** On the 74 conversation messages:

| | Before | After |
|---|---|---|
| Router input per message | 9,110 tokens | 1,177 tokens |
| Messages routed as expected | 69 | 71 |

One of the three unexpected routes did harm: a question about on-call duty was treated as small
talk and answered without searching. The router had routed it well before the change, so this
cost is real, if rare.

**Decision.** Send only the conversation. A poisoned document can also no longer influence
routing directly.

**A failed attempt worth knowing.** One sentence of the router prompt was first shortened,
because it mentions document excerpts. That changed the search queries the router writes, and
less evidence was found:

| Router prompt | 12 × 512, three runs | 20 × 256, three runs |
|---|---|---|
| Original sentence | 93.1%, 90.0%, 90.0% | 90.0%, 91.5%, 91.5% |
| Shortened sentence | 87.7%, 85.4%, 87.7% | 87.7%, 89.2%, 88.5% |

The original sentence was restored. **Measure search again after any edit of the router prompt**,
even one that looks unrelated.

## 4. Answers cite their sources, and only those are returned

**Problem.** Every source in the conversation was listed under each answer, 7 to 10 on average,
even when the answer said the documents did not cover the question. Nothing told readers which
source supported which statement.

**Decision.** The model cites documents next to each point, with tags such as `<cite>5, 2</cite>`.
The service turns them into `[1][2]`, numbered in order of appearance, also while streaming. The
response lists exactly the sources cited, with the same numbers, and none if nothing is cited.
Tags are used because a plain `[5]` can also come from a document's own references or from code.
Earlier answers in a conversation are renumbered for the model, since its documents change.

**Evidence.** One run each, compared with the previous design: a single note with the sources
at the end of the answer, and every source listed when the note was missing. The questions
used low reasoning in both.

| | Note at the end | Cited inline |
|---|---|---|
| Correct, 130 questions with an answer | 118 | 121 |
| Correct, 40 questions without an answer | 37 | 37 |
| Correct, 74 conversation messages | 71 | 71 |
| Sources listed per answer, questions with an answer | 1.5 | 1.5 |
| Sources listed per answer, questions without an answer | 1.3 | 0.9 |
| Needed sources that were listed, questions | 163 of 175 | 166 of 175 |
| Needed sources that were listed, conversations | 65 of 66 | 65 of 66 |
| Output tokens per answer, questions with an answer | 467 | 490 |

The small differences in correct answers are within the variation between runs. In the 244
answers, no tag reached the user and every number had its source. The conversations of the previous
design used default reasoning.

**Consequences.** Citing inline costs about $0.05 more per 1,000 answers than the note did. Whether
each citation supports its own sentence was not measured: they are a good guide and not a proof.
If a prompt managed in Langfuse does not ask for the tags, answers have no citations and no
sources.

## 5. The two searches keep equal weight and no extra cutoff

Search by meaning and by keywords are combined by rank (RRF). Evidence found with 12 × 512, on
the half used for choosing and the half held out:

| Combination | Choosing | Held out |
|---|---|---|
| **Equal weight by rank (now)** | 86.2% | 90.8% |
| Meaning only | 73.8% | 83.1% |
| Keywords only | 81.5% | 86.2% |
| Weighted scores, five weights from 0.4 to 0.8 | 83.1–87.7% | 87.7–92.3% |
| Weighted 0.6, drop below 0.3 of the best | 87.7% | 86.2% |
| Weighted 0.6, drop below 0.4 | 83.1% | 84.6% |
| Weighted 0.6, drop below 0.5 | 80.0% | 78.5% |
| Weighted 0.6, drop below 0.6 | 73.8% | 73.8% |
| At most 2 chunks per document | 81.5% | 84.6% |

Using both searches clearly beats either one. Weights gave no gain beyond noise, and cutoffs save
tokens by losing evidence. Taking 30 candidates from each search instead of 15 made no clear
difference.

## 6. Reasoning stays at the model's default

`AI_SERVICE_CHAT_OPTIONS` and `AI_SERVICE_CHAT_NANO_OPTIONS` can limit how much the models
reason. With `gpt-6-luna`, on the benchmark:

| Reasoning | With an answer (130) | Without one (40) | Conversations (74) | Cost of 1,000 new questions |
|---|---|---|---|---|
| Model default | 120, 119 | 40, 40 | 74 | $0.73 |
| Low | 115, 119 | 40, 40 | 71 | $0.70 |

Low saves about 4% and was never better. With so few runs it may not be worse either, but there
is no reason to set it. The router was right on 59 of 59 messages with the default, low and no
reasoning at all.

With the GPT-5 models it was worth it. The same version on the 170 questions:

| Reasoning | With an answer (130) | Without one (40) | Cost of 1,000 |
|---|---|---|---|
| Model default (two runs) | 119, 120 | 37, 37 | $2.89 |
| Low (one run) | 118 | 37 | $1.90 |

Two answers marked wrong in the low run were right when read by hand. **So it depends on the
model, and it is a setting without a default.** Not every provider accepts it either.

## 7. Lower limit of similarity: 0.1

`RAG_THRESHOLD_SCORE` drops the chunks whose meaning is too far from the question. It was 0.3.
Complete answers were compared on three collections. In the smallest, the one-page handbook of
`examples/`, the 10 questions with an answer were asked in Spanish, French, German and
Portuguese. The table counts the correct answers:

| Limit | Handbook, another language (10) | Handbook, no answer (16) | Samples, no answer (20) | Benchmark, no answer (40) |
|---|---|---|---|---|
| 0.3 | 2, 5 | 15, 14 | 19 | 38, 38 |
| 0.2 | 8, 6 | 16, 16 | 19 | 36 |
| **0.1** | **10, 10** | 16, 16 | 20 | 37, 35 |
| None | 10, 10 | 16, 16 | | |

Two numbers are two runs. For the handbook questions in another language, the best chunk scored
between 0.13 and 0.39. Unrelated questions scored from below 0 to 0.17, and the assistant still
said that the handbook does not cover them.

The rest of the benchmark, to see what is lost:

| | 0.3 | 0.1 | None |
|---|---|---|---|
| Correct answers to questions in English (120) | 112 | 112 | |
| Correct answers in conversations (74) | 71 | 71 | |
| Listed sources that have the evidence, questions in English | 86% | 86% | |
| Chunks from the right document, questions in English | 30.4% | 30.6% | 30.6% |
| Text found for a question in English, in tokens | 7,025 | 7,060 | 7,060 |
| Text found for a question about something else (12), in tokens | 2,321 | 5,363 | 6,408 |

- **Precision does not drop**, because `RAG_FINAL_K` already caps the chunks. In a collection of
  this size the places fill up at any limit: only 9 of the 120 questions got different chunks.
- **Questions without an answer** got 72 of 80 right with 0.1 and 76 of 80 with 0.3. Read by
  hand, most of the extra errors do say that the documents lack the fact. One answer in 80 was
  worse, and it was right in the other run. A small loss cannot be ruled out.
- **The cost is in questions about something else**, which send more than twice the text. A
  limit of 0.1 still removes some of it, so it is better than none.

These scores belong to `text-embedding-3-small`. Measure again with another model.

## 8. Not adopted

| Technique | Why not |
|---|---|
| Searching with the user's words as well as the router's query | With GPT-5 nano's queries it found 92.9% instead of 89.7%. With `gpt-6-luna`, which writes better ones, 91.2% instead of 90.9% (three indexes, three queries per question) and 96.3% instead of 96.7% in follow-ups. Not worth another embedding per question |
| Local reranker | 0.4 to 0.5 s per chunk on a laptop processor: 11 to 15 s for 30 candidates. Worth another look with a GPU |
| Knowledge graph (GraphRAG) | Not tested here. It calls a model on every chunk while indexing, which goes against the cost goal |
| Agent loop that searches repeatedly | Not tested here. It multiplies the model calls for every question |
| Context written by a model for each chunk | Not tested here. One more model call per chunk |

## 9. Open questions

- **More text for the hard questions.** With 30 candidates from each search and 30 chunks
  (`RAG_RETRIEVAL_K=30`, `RAG_FINAL_K=30`), complete evidence went from 90.9% to 93.5% of the
  questions, for half as much text again in every one. Everything in both lists of 30 would give
  96.4%, so more than half of the misses are there but too low in the order. The rest are not among
  the candidates at all.
- **A stronger embedding model.** Most missed evidence is worded very differently from the
  question. `text-embedding-3-large` was not available for these tests.
- **Questions about rules that look like requests.** "Can I ask the assistant to write a
  performance review?", asked in Spanish, was answered from general knowledge in most runs, before
  and after these changes. The documents forbid it.

## Repeating the measurements

See [evaluation.md](evaluation.md#benchmark).
