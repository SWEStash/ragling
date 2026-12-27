# DocPairs v2 Datasheet

Version 2, published December 10, 2024. Maintained by the language models team (Marcus Oller).

## What it is for

DocPairs collects questions about business documents together with the passage that answers them and a written answer. Embedding models use the question and passage. Question answering models use all three. The documents are manuals, shipping terms, return policies, internal procedures, and product sheets supplied by customers, plus public government publications on transport and trade.

## Composition

Version 2 holds 412,000 pairs drawn from 38,500 documents. All of it is in English.

| Origin | Pairs | Share | Notes |
|---|---|---|---|
| Written by annotators | 96,000 | 23.3% | question written after reading the passage |
| Mined from support threads | 234,000 | 56.8% | agent linked a document in the reply |
| Synthetic | 82,000 | 19.9% | generated from a passage, then filtered |

Documents date from January 2019 to September 2024. They were cut into passages of at most 220 words along paragraph borders, giving 1.36 million passages, of which about a quarter have at least one question.

Every question also comes with three hard negatives: passages that BM25 ranks high and that do not hold the answer. They were not checked by hand. In a sample of 500, we found that 6% did in fact answer the question.

## Splits

| Split | Pairs |
|---|---|
| Train | 370,800 |
| Validation | 20,600 |
| Test | 20,600 |

Pairs were assigned at random. This means that two questions about the same document may fall into different splits. We measured the overlap: 9% of the test passages also occur in train with another question. For question answering this is tolerable; for embeddings, be careful, since a model can score well by remembering passages.

Synthetic pairs are present in all three splits in the same proportion. To test on human questions only, filter with `origin != 'synthetic'`, which leaves 16,500 test pairs.

## Questions without an answer

24,700 pairs, or 6.0%, have a question that the passage does not answer. They have an empty answer and `answerable = false`. All were made by exchanging the passage for another from the same document, so they are easy to recognize: the passage usually has nothing to do with the question. A model that handles these well may still invent answers when a passage is close but incomplete.

## Distribution

Questions average 11 words and answers 34. By type, 48% ask for a fact, 29% for a procedure, 15% ask yes or no, and 8% ask for a comparison. Logistics terms and policies account for 61% of the documents, product information for 27%, and government publications for the remaining 12%.

A few documents dominate. The 100 most used ones supply 14% of all pairs, headed by the Vantis Parcel claims handbook with 5,900.

## Missing data

The document title is missing for 8.3% of the pairs, mostly scanned files. The publication date is missing for 17%. For mined pairs the answer is the agent's reply with greetings removed. In around 4% of those the reply only says something like "see the attached document", and the answer field is worthless although it is not empty.

## Deduplication

Two pairs are treated as duplicates if their questions are identical after lowercasing and removing punctuation and their passages are the same. This took out 31,000 pairs. Paraphrases of the same question remain, on purpose at first, although it did inflate the weight of common topics such as lost parcels.

## License and access

Customer documents were provided by Vantis Parcel, Norrland Freight, Cartavio Retail, and Ebro Parts. Each agreement allows training of question answering and search models hosted by Quillmere. Government publications are in the public domain. The compiled set may not be published.

Read access is granted through `docpairs-read` to everyone in the language models and search teams, others on request. Ebro Parts requires that access to its documents be logged by person. For that reason its passages are in a separate folder with a separate group, `docpairs-ebro`.

## Known issues

- **DP2-01.** Tables were flattened row by row without column headers. Questions about a value in a table often cannot be answered from the passage as stored. About 7,000 pairs are affected.
- **DP2-03.** The text of 640 scanned documents contains recognition errors, most often "1" for "l" and lost decimal points. Prices and weights from those are unreliable.
- **DP2-04.** Mined questions contain the customer's order context ("same problem as last week"), which makes no sense without the thread.
- **DP2-06.** The synthetic part uses the words of the passage too closely. On average 62% of the content words of a synthetic question occur in its passage, against 38% for questions by annotators.

## Contact

Use #docpairs for questions. Report documents that should not have been included to Data Governance directly, and do not wait for the next release.
