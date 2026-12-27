# DocPairs v3 Datasheet

Version 3, published November 18, 2025. Maintained by the language models team (Marcus Oller).

## Overview

DocPairs v3 is the training and test source for the Plover question answering models and for the Sandpiper embedding model. It contains 968,000 records, each with a question, a passage, an answer or an explicit "no answer", and the exact words in the passage that support the answer. The records come from 91,200 documents dated between January 2019 and August 2025.

| Origin | Records | Share |
|---|---|---|
| Mined from support threads | 464,700 | 48.0% |
| Written by annotators | 271,000 | 28.0% |
| Synthetic | 232,300 | 24.0% |

By language: 82% English, 11% Spanish, 7% French. Question and passage are always in the same language; there are no cross-language records.

## Splits

Splits are made by source document. All records of a document, with every revision of it, stay on one side, so no passage in test has been seen in train.

- Train: 910,000 records
- Validation: 29,000 records
- Test: 29,000 records

All synthetic records are in train. That puts their share within train at 25.5%. Validation and test consist of records from annotators and from support threads, half and half, and each test record was reviewed by a second person.

The test split also has a protected part, called the vault, with 4,000 records that nobody outside Data Governance can read. Results on it are computed on request, at most once per model version.

## Unanswerable questions

140,000 records (14.5%) have no answer in their passage. They were made in three ways:

1. 71,000 where an annotator wrote a question that the passage seems to answer but does not.
2. 43,000 where the sentence holding the answer was removed from the passage.
3. 26,000 where the question contains a wrong assumption, such as a fee that does not exist.

The field `no_answer_reason` holds the reason code from the annotation guideline for the first and third groups. It is null for the second.

## Passages and negatives

Documents are cut into passages of up to 300 words with the section heading repeated at the top. Tables are kept in Markdown and always include their header row; a table longer than the limit is divided by rows, and the header is repeated.

Each question has seven hard negatives, four found with BM25 and three with an embedding model. An automatic filter removed those that seemed to answer the question, and a hand check of 1,000 afterward found 1.8% that still did.

## Distribution

The average question has 13 words and the average answer 29. Facts are asked for in 41% of the questions, procedures in 27%, comparisons in 14%, yes or no in 11%, and dates or validity in 7%. No document may contribute more than 400 records, so the largest source of the set supplies less than 0.05% of it.

| Domain | Documents |
|---|---|
| Shipping terms and claims | 34,800 |
| Product sheets and catalogs | 26,100 |
| Internal procedures | 17,900 |
| Government publications | 12,400 |

## Missing data

Titles are missing for 2.2% of the documents and publication dates for 9.4%. Records mined from support threads have no annotator identifier. Supporting words are missing in 1.3% of the answerable records, all of them mined ones where the agent paraphrased freely; these are marked `span_status = 'unlocated'` and should not be used to train citations.

## Deduplication

Questions were compared by embedding within each language, and records with a cosine similarity of 0.94 or more that also share the passage were reduced to one, keeping the version by an annotator if there was one. A total of 118,000 records were removed. Near-identical documents (yearly editions of the same terms) were grouped before splitting and not removed, because telling editions apart is one of the things we want the models to learn.

## License and access

Six customers provide documents: Vantis Parcel, Norrland Freight, Cartavio Retail, Ebro Parts, Alcor Beauty, and Maple & Finch Grocers. The agreement with Alcor Beauty covers search and embeddings but excludes generative models, so its 38,600 records must be removed with `license_scope != 'search_only'` before fine-tuning an answering model. The training job template does not do it for you.

Use the group `docpairs3-read`. Access lasts as long as the project named in the request, within the maximum set by the retention policy. The vault has no group.

## Known issues

- **DP3-02.** French passages were cut by a rule that mishandles "Art. 12." and similar abbreviations. About 5,100 passages begin in the middle of a clause.
- **DP3-05.** In 2,300 synthetic records the answer states a unit (days, pounds) that the passage does not mention. A list of identifiers is in `dp3-05-exclude.txt`; leave them out.
- **DP3-06.** Yes-or-no questions are skewed: 71% of the answers are "yes".
- **DP3-09.** Eleven customer documents were withdrawn after publication at the request of Norrland Freight. Their 940 records were deleted on February 3, 2026, so a recent copy has 967,060 records. This is the only change ever made to the files.

## Contact

#docpairs, or the language models team's weekly office hour. For anything about rights in a document, write to Data Governance.
