# Model card: Sandpiper 2.1

Released February 17, 2026. Owner: language models team. Contact: Marcus Oller.

## Overview

Sandpiper turns a text into a vector of 768 numbers, so that texts with a similar meaning end up close together. It is a transformer encoder with 110 M parameters, trained on DocPairs v3 and served on CPU. Its main job is search: a question is compared with passages, and the nearest ones are returned to a person or to a question answering model.

Other supported jobs are finding near-duplicate documents and matching a new question with a list of answered ones.

## How to call it

Texts need a prefix that says which side they are on: `query: ` for what the user typed and `passage: ` for what is stored. Leaving the prefix out is the most common mistake we see. Nothing fails, but Recall@10 on our test set drops by 6.2 points.

| Item | Value |
|---|---|
| Vector size | 768 |
| Longest passage | 512 tokens |
| Longest query | 64 tokens |
| Pooling | mean over tokens |
| Vector length | normalized to 1 |
| Similarity | cosine, equal to the dot product here |
| Languages | English, Spanish, French |

Text beyond the limits is cut without a warning. Split long documents before the call, ideally at headings, and repeat the title in each part.

Vectors from different versions live in different spaces. Everything in an index has to be computed again when moving to 2.1, and queries must use the same version as the passages. A mixed index does not raise an error. It returns nonsense.

## Results on the internal test set

12,500 queries against a fixed collection of passages, with at least one passage marked as relevant for each query. The three query types add up to the total.

| Slice | Queries | Recall@10 | nDCG@10 |
|---|---|---|---|
| All | 12,500 | 0.914 | 0.803 |
| Full questions | 7,500 | 0.931 | 0.829 |
| Keywords | 3,600 | 0.902 | 0.786 |
| Identifiers and codes | 1,400 | 0.853 | 0.707 |
| Spanish | 1,900 | 0.887 | 0.768 |
| French | 1,100 | 0.871 | 0.749 |

MRR@10 over all queries is 0.771. Identifiers are the weak point of any embedding model, since a part number has no meaning to capture. Combine Sandpiper with keyword search such as BM25 if users search for codes.

## Decision thresholds

Cosine values are not probabilities, and they are not comparable with those of other embedding models. These limits were set for version 2.1:

| Use | Limit | Meaning |
|---|---|---|
| Search | 0.42 | Passages below this value are dropped |
| Matching answered questions | 0.74 | The stored answer can be suggested |
| Near-duplicates | 0.91 | The two texts are shown as duplicates |

The limit for search is loose on purpose. It removes obvious noise and leaves the ordering to the next step. The limit for duplicates was chosen for a precision of 0.95 on 3,000 pairs. In contracts it is too low: two contracts with different parties and the same clauses easily reach 0.93.

## Known failure modes

- **Negation.** "Can be shipped by air" and "cannot be shipped by air" have a similarity near 0.9. Search will return both, and the reader has to notice.
- **Numbers.** "Within 14 days" and "within 40 days" are almost the same to the model.
- **Very short queries.** One-word queries give scores in a narrow band, so the search limit either keeps everything or removes everything.
- **Boilerplate.** Passages that begin with the same legal notice cluster together. Remove the notice before indexing.
- **Wrong side.** Two stored passages compared with each other should both use the passage prefix. Using the query prefix on one side lowers the score by about 0.05.

## Out of scope

Sandpiper is not a classifier. For ticket labels use a model trained for them. Images, audio and source code are not supported. Searching in one language for documents in another works in some cases, but it was not a training goal and we give no figures for it. Vectors should be handled with the same care as the text they come from, because part of the text can be recovered from them. Do not use similarity between two people's writing to draw conclusions about the people.

## Checks before going live

1. Take 100 real queries from the customer and mark the correct passage for each.
2. Measure Recall@10. If it is below 0.80, look at how the documents were split before looking at the model.
3. Read the 20 worst queries by hand. Usually half of them share one cause.
4. Only then change the search limit, in steps of 0.02.

A customer sample of 100 gives a margin of about six points at a recall of 0.90, so do not celebrate or worry about a difference of two.
