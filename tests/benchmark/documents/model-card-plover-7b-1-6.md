# Model card: Plover-7B 1.6

Released December 9, 2025. Owner: language models team, Marcus Oller.

## Overview

Plover-7B answers questions from documents that are given to it. It is a decoder language model with 7 B parameters, fine-tuned with LoRA from a public open-weight model on DocPairs v3. It runs on GPU. It does not search: a retrieval step has to find the passages, and the model writes an answer from them with citations, or says that the passages do not contain it.

Intended for manuals, contracts, shipping rules, internal procedures and product sheets. The reader is assumed to be an employee who can open the source and check.

## Inputs and limits

- Context window: 16,384 tokens, for the instructions, the passages, the question and the answer together.
- Up to 8 passages per question. More are accepted, but quality drops, as the test below was run with 8.
- Languages: English and Spanish.
- Default decoding: temperature 0.1, at most 700 new tokens.
- Tables should arrive as Markdown. Tables flattened to plain text lose their column headings, and the model then guesses them.

Conversation history can be included, but it uses up the same window. We keep the last three turns in our own products.

## Results on the internal test set

The test set has 3,200 questions: 2,560 that the passages answer and 640 that they do not. Human graders marked each answer as correct or not. Groundedness is the share of sentences supported by the cited passage.

| Measure | Value |
|---|---|
| Answer correctness, answerable questions | 0.842 |
| Groundedness | 0.931 |
| Citation precision | 0.918 |
| Correct refusal, unanswerable questions | 0.886 |
| Wrong refusal, answerable questions | 0.041 |

Correctness by slice. The first three rows add up to all answerable questions.

| Slice | Questions | Correctness |
|---|---|---|
| Answer in a single passage | 1,600 | 0.888 |
| Answer needs several passages | 620 | 0.790 |
| Answer inside a table | 340 | 0.722 |
| Spanish | 410 | 0.803 |
| Scanned documents | 290 | 0.731 |

## Decision thresholds

A small classifier reads the answer and the passages and returns a grounding score between 0 and 1. The calling application decides with it:

| Grounding score | What the user sees |
|---|---|
| 0.62 or higher | The answer with its citations |
| 0.50 to 0.62 | The answer with a "check the source" notice |
| Below 0.50 | No answer, only the passages |

The upper value is stored as `min_grounding_score`. On the test set, 6.8% of the answers fall into the middle band. Raising the upper value to 0.75 doubles that band and prevents few additional mistakes, so we do not suggest it.

## Known failure modes

- **Two versions of a rule.** If the passages contain an old and a new version, the model often merges them into one smooth answer. Filter by validity date before the call.
- **Arithmetic.** Sums across table rows are wrong about one time in three. Let the application calculate.
- **Negated conditions.** "Not required unless" is sometimes turned into "required". This is rare, but it is hard to notice, and it is the error that upset customers most.
- **Partial answers.** When a question has two parts and only one is covered, the model answers that part and does not mention the other. Refusal is all or nothing.
- **Position.** Facts in the middle passages are used less than those in the first and the last. Put the best passage first.
- **Long quotations.** Asked to quote, it may change small words. Copy the quotation from the passage and not from the answer.

## Out of scope

No legal, medical or tax advice. No open questions without passages: the model will then answer from what the base model remembers, in a confident tone and without a source. No code generation, no translation service, and no decisions about people. It must not be the only step before an action that cannot be undone, such as releasing a held shipment.

Do not use it to grade or label training data for another model without a human check.

## Safety behavior

Instructions hidden inside passages are a real risk. In a set of 300 passages with planted instructions, the model followed 9. The application must therefore treat the output as text and never as a command. Requests for personal data that is present in the passages are answered, because the model cannot know who is asking. Access control belongs before retrieval.

## Practical advice

Ask one thing per question. Name the product, the country or the year, since the passages often cover several. If answers seem vague, look at the passages first: in our own support cases, the right text was missing far more often than the model misread it. When comparing prompts, keep the temperature at 0.1 and use at least 200 questions, as differences under two points are noise.
