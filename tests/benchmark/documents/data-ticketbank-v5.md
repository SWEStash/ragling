# TicketBank v5 Datasheet

**Version:** 5 · **Released:** February 17, 2026 · **Steward:** Data Governance · **Consumers:** Heron model family

TicketBank v5 is the support-ticket set to use for all new work on ticket classification. It covers six customers and three languages, and every ticket has a primary label from the 42-label support taxonomy. Tickets labeled by our own annotators may have a secondary label as well.

## Contents and sources

The release holds 4,412,300 tickets created between January 1, 2023 and November 30, 2025. There are no synthetic tickets in it. We tried generating some for the rare customs labels and left them out, because annotators could pick the generated ones out of a mixed pile almost every time.

| Source | Tickets | Share | Channels |
|---|---|---|---|
| Vantis Parcel | 1,412,000 | 32.0% | web form, email, app |
| Cartavio Retail | 1,059,000 | 24.0% | chat, email |
| Norrland Freight | 617,700 | 14.0% | email, web form |
| Maple & Finch Grocers | 573,600 | 13.0% | chat, app |
| Alcor Beauty | 397,100 | 9.0% | chat, web form |
| Dorval Books | 352,900 | 8.0% | email |

English accounts for 84% of the tickets, Spanish for 10%, and French for 6%. Dorval Books is the reason for most of the French text. Language is detected on the full customer side of the conversation, not only on the opening message.

A row contains the customer's messages (up to twelve), channel, creation time, customer code, language, `label`, `label_secondary`, and `label_source`. Agent replies are delivered as a separate file, `agent_replies.parquet`, which needs its own access request.

## Splits

The split is by creation time:

| Split | Created | Tickets | Share |
|---|---|---|---|
| Train | January 1, 2023 to July 31, 2025 | 3,882,900 | 88% |
| Validation | August 1 to September 30, 2025 | 264,700 | 6% |
| Test | October 1 to November 30, 2025 | 264,700 | 6% |

The two smaller splits were sampled down to the same size, and the surplus of about 9,000 tickets was discarded and not moved to train. Peak season is under-represented in the test period: the days after Thanksgiving are there, December is not. If you report results by month, say so.

## Labels

Mapped resolution codes remain the main source. On top of them, 132,000 tickets carry labels from our annotators. Of those, 48,000 form the gold subset, labeled between November 2025 and January 2026 with the release candidate of edition 4 of the ticket labeling guidelines. All gold tickets come from the validation and test periods. Agreement on the doubly labeled part of the gold subset (9,600 tickets) was a Cohen's kappa of 0.84 for the primary label.

For the mapped labels, a hand check of 2,000 tickets found 118 that an annotator disagreed with, or 5.9%. The worst source was Norrland Freight at 9.5%, where agents tend to close anything about paperwork as "general".

## Class balance

`delivery.status` leads with 12.9%, then `return.request` with 10.2% and `delivery.late` with 7.7%. The smallest label is `customs.document_request` with 8,400 tickets (0.19%). It is one of three labels below 10,000; the others are `account.merge` and `billing.tax_exempt`. The ratio between the largest and the smallest label is about 68 to 1.

The balance differs a lot by customer. Dorval Books has no tickets at all for 11 of the 42 labels, including everything under `customs`, so do not compute per-customer macro averages without dropping the empty ones.

## Missing data

- `subject` is empty in 3.1% of the rows. Chat tickets now have a null here by design and are left out of that percentage.
- `customer_tier` is empty in 2.4%.
- `order_reference` is empty in 19.5%, mostly questions asked before buying.
- `closed_at` is empty in 0.8%, tickets that were still open at export.

## Deduplication

Text was normalized (lowercase, collapsed whitespace, masked placeholders reduced to one token) before comparing. Near duplicates were detected with MinHash using 128 permutations over 5-word shingles, with a Jaccard threshold of 0.85. The process removed 391,000 tickets. It ran across the whole period, so a ticket in the test period that closely resembles one from train is removed from the test side.

## License and access

Training of Quillmere models is allowed under all six customer agreements. Dorval Books additionally limits use to ticket classification, which means its rows must be filtered out (`source != 'DORV'`) before the data is used for question answering, embeddings, or anything else. Redistribution is forbidden everywhere.

Access is through the group `tb5-read`. Membership in the group for the previous version does not carry over. The masking audit found 2 unmasked direct identifiers in 2,000 sampled tickets, and both were corrected throughout the files.

## Known issues

- **TB5-01.** App tickets from Vantis Parcel before June 2024 are recorded with the channel `web`. The app launched in February 2024, so about four months are affected.
- **TB5-03.** Around 7,300 Maple & Finch Grocers chats were cut at 1,000 characters by the customer's export tool. They can be recognized by `truncated = true`.
- **TB5-04.** Spanish tickets have a secondary label far less often than English ones (3% against 9%). We think this is an annotator habit and not a real difference.
- **TB5-06.** Alcor Beauty changed its return form in September 2025, and `return.request` rose by about four points for that customer within the validation period.

Report anything else in #ticketbank.
