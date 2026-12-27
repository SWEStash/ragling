# Question and Answer Pair Labeling Guideline

Edition 2, effective September 8, 2025. Owner: language models team, with Data Governance. This guideline is for people who write and check the records of DocPairs: a question, a passage, an answer, and the evidence for it.

## Before you start

A record is good if a colleague who has only the passage would give the same answer as you, and would point to the same words. Everything below follows from that.

You will do one of three jobs in a session: writing questions, answering questions, or checking. You never check your own records, and the tool will not let you answer a question that you wrote.

## Writing questions

You see the title of a document and a summary of two or three lines, not the passage. Write what somebody at a customer's help desk would type. This order matters: people who read the passage first borrow its words.

- Three to 25 words. Incomplete sentences and small typing errors are fine if they are natural.
- One thing per question. "What is the fee and who pays it" is two records.
- No references to the document itself ("in section 4", "the table above").
- Include what is needed to tell similar documents apart. "What is the weight limit" is useless if there are nine services. "Weight limit for overnight air" is right.

After you submit, the tool compares your question with the passage. If more than half of its content words also occur in the passage, it is sent back for rewording. Product names and codes are not counted.

## Answering

Answers are written in complete sentences in your own words, with a maximum of 60 words. Give the answer first and any condition afterward. Copy numbers, dates, and units exactly; do not convert or round. If the passage says "10 business days", then "two weeks" is wrong.

### Marking the evidence

Mark the shortest stretch of text that proves the answer. You can mark up to three separate stretches. If two places prove it equally well, choose the shorter one, and if they are equally long, the first. For a table, mark the full row, and the header row as a second stretch if the column names are needed.

## When there is no answer

Set the record to "not answerable" and choose a reason code. Do not write an apology in the answer field; leave it empty.

| Code | Meaning | Example |
|---|---|---|
| NA-1 | The passage is about the subject but does not say this | asks for the Sunday cutoff, only weekdays are listed |
| NA-2 | The question can be read in two ways that have different answers | "the limit", with one limit for weight and one for size |
| NA-3 | The question assumes something untrue | asks how much the pickup fee is, pickup is free |
| NA-4 | The answer depends on something outside the passage | "as agreed in your contract" |
| NA-5 | The passage is damaged or unreadable | broken table, scan errors |

NA-5 records go to a repair queue and are not used until fixed. If two codes fit, use the lower number, except that NA-3 always wins over NA-1.

About one question in seven should end up here. If you have had none in a session of 50, you are probably stretching the passages.

## Checking

The checker sees the question and passage first, marks the evidence without seeing the first person's, and then compares. There are three outcomes: accept, fix (small corrections, record keeps its writer), and reject. A record rejected twice is deleted.

Reject for a wrong fact, evidence that does not prove the answer, or an answer containing knowledge from outside the passage, even when it is true. Fix for spelling, length, or evidence that is a few words too long.

## Agreement

15% of the questions are answered by two people. We follow three figures every two weeks:

- Agreement on whether the question can be answered, Cohen's kappa: at least 0.78.
- Overlap of the marked evidence, token-level F1: at least 0.85.
- Answers judged equivalent by a third person: at least 92%.

When a figure is under target for two periods in a row, the lead goes through 50 disagreements with the group and adds examples to this document. We do not stop the work, since the two-person check catches most problems.

Conflicts between writer and checker are decided by the language lead for English, Spanish, or French. The decision must be explained in one sentence, and it goes into the shared log.

## Pace and training

A session is at most four hours. Typical pace is 12 to 15 written questions or 20 answers an hour. New people do 60 training records and are accepted when at least 52 pass a full review. During the first month a lead reviews one in four of their records; later it is one in twelve.

## Sensitive material

Skip a passage with an unmasked person's name, a price agreed with a single customer, or a password, and use the "Sensitive" button. Prices from public catalogs are fine. Never put real customers' names into a question. Invent nothing that looks like a real order number.

## Things we see too often

- Questions beginning "According to the policy". Nobody at a help desk talks like that.
- Answers that repeat the question in full before getting to the point.
- Evidence covering a whole paragraph, "to be safe".
- Yes-or-no questions whose answer is always yes. Try to write as many that end in "no".
