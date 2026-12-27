# Model card: Plover-13B 1.3

Released May 19, 2026, as a limited preview. Owner: language models team, Marcus Oller.

## Overview

Plover-13B is the larger document question answering model: 13 B parameters, a LoRA fine-tune of a public open-weight decoder model, trained on DocPairs v3 and served on GPU. Given passages and a question, it writes a cited answer or declines. It accepts more text than the 7 B model and copes better with tables and with answers that are spread over several places.

Preview means that behavior may change between minor versions and that access is switched on per customer by the language models team. Do not build a public feature on it yet.

## Where it helps

- comparing clauses from several contracts;
- tariff and rate tables;
- long procedures where the condition and the exception are pages apart.

For short factual lookups the smaller model gives nearly the same result.

## Inputs and limits

The context window is 32,768 tokens and up to 20 passages can be sent. English and Spanish are supported. French questions often work, but they were not evaluated and should not be offered to customers.

Default decoding is temperature 0.2 with at most 1,100 new tokens. The limit is higher because comparisons need room. The model also tends to use the room it is given, so set a lower limit for lookups.

## Results on the internal test set

3,200 questions, of which 2,560 can be answered from the passages and 640 cannot. Graders were not told which model wrote the answer.

| Measure | Value |
|---|---|
| Answer correctness, answerable questions | 0.886 |
| Groundedness | 0.948 |
| Citation precision | 0.937 |
| Correct refusal, unanswerable questions | 0.920 |
| Wrong refusal, answerable questions | 0.032 |

| Slice | Questions | Correctness |
|---|---|---|
| Answer in a single passage | 1,600 | 0.915 |
| Answer needs several passages | 620 | 0.856 |
| Answer inside a table | 340 | 0.803 |
| Spanish | 410 | 0.861 |
| Scanned documents | 290 | 0.779 |

The first three slices make up the full set of answerable questions. An extra run with 20 passages instead of 8 gave a correctness of 0.871 on the same questions. More context is possible, but it is not free of cost: irrelevant passages still distract the model.

## Decision thresholds

| Grounding score | What the user sees |
|---|---|
| 0.57 or higher | The answer with its citations |
| 0.44 to 0.57 | The answer with a "check the source" notice |
| Below 0.44 | No answer, only the passages |

The scores come from a grounding classifier fitted to this model's own answers. It returns lower values for long answers, and that is why the limits are what they are. Never apply another model's limits here. During the preview, applications must log the score with every answer.

## Known failure modes

- **Too much text.** Answers run long. About one in eight contains a correct but unrequested paragraph, often a list of related rules.
- **Invented comparison.** When asked to compare A and B while the passages only describe A, the model may describe B from general knowledge. The refusal rate for such questions is only 0.81.
- **Wrong citation, right answer.** With many similar passages, the answer can cite a sibling of the correct source. Users who click the link then think that the answer is false.
- **Units.** Tables that mix pounds and kilograms lead to conversions nobody asked for. In a small check, one conversion in ten was off.
- **Repeated headers.** Multi-page tables with a repeated header row are sometimes read as two tables, and a total is given for the first one only.

## Out of scope

Legal, medical and tax advice, answering without passages, agents that act on systems, and scoring or ranking people. Text for publication under a customer's name is excluded during the preview. The model has not been tested for summarizing whole documents, and the few summaries we read left out exceptions.

## Safety behavior

In the set of 300 passages with planted instructions, 5 were followed. As with any model of this kind, the output must be treated as text. The model does not store questions. Personal data in the passages can appear in the answers, so control access before retrieval.

## Conditions for leaving the preview

The team wants three things before general release: correctness of at least 0.82 on table questions, a refusal rate of 0.90 or better on one-sided comparisons, and four weeks without a change to the prompt format. None of them is met today. There is no date.

## Feedback

Send the question, the passages, the answer and the grounding score. A screenshot alone cannot be used. Reports on tables are the most valuable now, and we answer those within five working days. Reports about style are collected but not answered one by one.
