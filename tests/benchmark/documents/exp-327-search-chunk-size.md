# EXP-327: Chunk size for document search

**Team:** search and answers. **Owner:** Priscilla Dunmore. **Reviewer:** Marcus Oller
**Dates:** June 9 to July 3, 2025. **Report:** July 11, 2025

## The short version

We split documents into pieces of 1,024 tokens before embedding them with Sandpiper. Pieces of 512 tokens find the right passage more often and lead to better answers from Plover-7B. Pieces of 256 tokens find even more and answer worse. We are moving to 512 with an overlap of 64.

## Hypothesis

Chunks smaller than 1,024 tokens raise recall@10 by at least 3 points, and answer accuracy does not fall.

The second half matters. Retrieval metrics nearly always improve with smaller pieces, because a small piece is about one thing. The reader, however, also has to understand it.

## Setup

- Collection: 41,000 documents assembled for the experiment, mainly carrier manuals and supplier contracts
- Questions: 1,200, each with the passage that answers it marked by an annotator
- Embedding: Sandpiper, cosine similarity, exact search, so that index settings play no part
- Reader: Plover-7B, greedy decoding
- Text given to the reader: a constant budget of 5,120 tokens. That is 5 chunks of 1,024, 10 chunks of 512, or 20 chunks of 256.

Keeping the budget constant is the main design choice. If every arm had received ten chunks, the largest size would have had four times the text of the smallest one, and we would have been comparing amounts of context.

A passage counts as found when at least 80% of it lies within the retrieved chunks.

## Results

Differences are against 1,024 tokens with no overlap, in points, on the 1,200 questions of this experiment.

| Chunk size | Overlap | Recall@10 | 95% CI | Answer accuracy | 95% CI |
|---|---|---|---|---|---|
| 512 | 0 | +3.3 | +1.2 to +5.4 | +1.6 | -0.6 to +3.8 |
| 512 | 64 | +4.1 | +2.0 to +6.2 | +2.4 | +0.2 to +4.6 |
| 256 | 0 | +4.4 | +2.2 to +6.6 | -2.3 | -4.5 to -0.1 |
| 256 | 32 | +4.8 | +2.6 to +7.0 | -1.9 | -4.1 to +0.3 |

Overlap helps a little in both sizes, mostly with answers that straddle a boundary.

### Why the small chunks answer worse

We read 100 answers in which 256 lost to 512. In 58 of them the right piece *had* been retrieved, but the condition that qualified it was in the next piece: a surcharge without the lane it applied to, a deadline without the word "except". A further 21 involved tables split between header and rows. The rest had no common cause.

### A quick look at reranking

As we had the data at hand, Priscilla put a public cross-encoder on top of the 512/64 arm to reorder the best 20 chunks. Answer accuracy moved by +0.8 points (CI -1.1 to +2.7). That was not planned, the depth of 20 was a guess, and the sample is too small for an effect of this size. We draw no conclusion in either direction.

## Decision

Adopted July 10, 2025: chunks of 512 tokens with an overlap of 64, and 10 chunks for the reader. Existing collections are re-embedded when their owners next reload them; there is no forced migration.

Exceptions agreed in the meeting:

- Collections made up of short pages (price lists, contact sheets) are not split at all when a page is under 700 tokens.
- Tables are kept whole up to 1,024 tokens, even though that breaks the general rule. Above that they are split by rows and the header is repeated.

Storage grows. The number of vectors in the test collection went from 318,000 to 702,000, a factor of 2.2, which is more than double because of the overlap.

## Open questions

Chunk size was tested with one reader. A reader that copes better with fragments might shift the balance toward 256, and one with a tighter context budget might do so too. We also used exact search throughout. An approximate index over twice as many vectors may lose some recall, and that loss would come out of the gain reported here.

## Follow-ups

1. A proper reranking experiment, with depth as a factor and enough questions to detect 2 points. By our calculation that takes about 1,800 questions. Owner: Priscilla. No date; it depends on having a CPU budget for the reranker.
2. Try splitting at headings and not at fixed lengths. Owner: Colm Haverford, September 2025.
3. Add the 21 broken tables to the regression set. Owner: Colm, done July 18, 2025.
