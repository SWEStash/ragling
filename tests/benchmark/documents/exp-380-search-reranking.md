# EXP-380: Reranking depth for document search

**Team:** search and answers. **Owner:** Priscilla Dunmore. **Reviewers:** Marcus Oller, Hana Whitcombe
**Dates:** August 10 to September 11, 2026. **Report:** September 18, 2026

## The short version

A cross-encoder that reorders the 50 best chunks from Sandpiper improves the answers of Plover-7B by 3.4 points and adds 310 ms at p95. Going to 100 chunks doubles the delay for almost nothing. Reordering only 20 gives about half of the benefit. We are taking 50, and we skip the step for queries that are just an identifier.

## Why now

An unplanned look at reranking a year ago ended without a conclusion, for lack of questions. Since then the test collection has grown and the search machines have cores to spare. The question we get from customers has also changed. They no longer say "it does not find it". They say "it finds it and then quotes something else", and that is an ordering problem.

## Hypothesis

Reranking improves answer accuracy by at least 2.0 points, with no more than 400 ms added to p95 latency.

## Setup

Chunks of 512 tokens with an overlap of 64 in every arm. The first stage returns the nearest chunks by cosine similarity. The cross-encoder is a public open-weight one with 33 M parameters, used as it comes, on CPU with 8 threads. The reader always gets 8 chunks.

Arms: no reranking (control), and reranking of the best 20, 50 or 100.

We used 1,800 questions over a collection of 66,000 documents. A judge graded each answer three times. No model was trained; what varies is the pipeline, so there is one run per arm and the uncertainty comes from the questions.

## Results

| Depth | nDCG@10 (points) | 95% CI | Answer accuracy (points) | 95% CI | Added p95 latency |
|---|---|---|---|---|---|
| 20 | +2.7 | +1.6 to +3.8 | +1.8 | +0.1 to +3.5 | 130 ms |
| 50 | +5.2 | +3.9 to +6.5 | +3.4 | +1.6 to +5.2 | 310 ms |
| 100 | +5.6 | +4.2 to +7.0 | +3.6 | +1.7 to +5.5 | 640 ms |

Differences are against the control, on the question set of this experiment. After Holm's procedure for three comparisons, all three gains in accuracy are significant, the smallest one narrowly (p = 0.038).

Between 50 and 100 the difference in accuracy is 0.2 points (CI -0.9 to +1.3). The depth of 100 also breaks the latency limit, so there was not much to discuss.

### Not every query benefits

| Query type | Questions | Accuracy change at depth 50 | 95% CI |
|---|---|---|---|
| Natural-language question | 1,290 | +5.0 | +2.8 to +7.2 |
| Keywords | 330 | +1.5 | -2.4 to +5.4 |
| Bare identifier (part number, contract code) | 180 | -4.4 | -8.3 to -0.5 |

The cross-encoder has never seen our part numbers, and it treats two codes that differ in one digit as near synonyms. The first stage has the same weakness, but keyword matching in front of it usually puts the exact hit first, and reranking then moves it down.

## Decision

Adopted on September 17, 2026, at a depth of 50. Queries that consist only of an identifier bypass the reranker; a regular expression decides, and it errs on the side of reranking.

Launch conditions:

1. 2% of queries stay without reranking for 60 days as a holdout, so that we can check the gain on real traffic.
2. If the reranker has not finished after 600 ms, the original order is used.
3. The depth can be set per collection. Collections with fewer than 500 chunks should turn reranking off, since the order hardly matters there.

## What we did not test

Fine-tuning the cross-encoder on our own data is the obvious next step and would probably help with identifiers. We also did not revisit chunk size. With a reranker in place, chunks of 256 tokens might become attractive again, as it could repair some of the ordering noise that comes with having twice as many candidates. Marcus wants that tested before anyone re-embeds anything.

Plover-13B was left out on purpose. Its context handling is different enough to deserve its own run.

## Follow-ups

- Priscilla: read out the holdout. Due November 30, 2026.
- Colm Haverford: fine-tune the reranker with 20,000 labeled query-chunk pairs, 3,000 of which must contain identifiers. Planned for February to April 2027.
- Hana: review why the judge disagreed with itself on 5.1% of the keyword queries, against 1.9% of the others.

## Cost

The test used about 1,900 CPU hours, two thirds of it in the depth-100 arm. In production, a depth of 50 takes roughly one additional 16-core machine for every 14 queries per second.
