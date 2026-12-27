# TicketBank v4 Datasheet

**Version:** 4 · **Released:** April 8, 2025 · **Steward:** Data Governance · **Consumers:** Heron model family

TicketBank is our collection of customer support tickets, each carrying one of the 42 labels in the company support taxonomy. Version 4 exists because the contracts signed with two retail customers during 2024 finally let us use their tickets for training, and because the freight tickets we had until then were too few to say anything useful about.

## What is in it

One row is one ticket: the opening message, up to nine follow-up messages, channel, creation time, customer code, language, and label. Version 4 contains 3,104,600 tickets created between June 1, 2022 and December 31, 2024. Agent replies are stored in a separate column and are not meant to be used as model input, since agents often name the category outright.

| Source | Tickets | Share | Channels |
|---|---|---|---|
| Vantis Parcel | 1,148,700 | 37.0% | web form, email |
| Cartavio Retail | 807,200 | 26.0% | chat, email |
| Norrland Freight | 527,800 | 17.0% | email |
| Maple & Finch Grocers | 372,500 | 12.0% | chat, app |
| Alcor Beauty | 248,400 | 8.0% | chat, web form |

By language the set is 91% English, 6% Spanish, and 3% French. Tickets in any other language were dropped at import. Mixed-language tickets are assigned the language of the opening message.

## Splits

Tickets were assigned at random, stratified by label and by source.

- Train: 2,794,140 tickets (90%)
- Validation: 155,230 tickets (5%)
- Test: 155,230 tickets (5%)

The assignment is stored in the `split` column and was made with a fixed seed after deduplication. Because the split ignores time, a customer campaign that produced hundreds of similar tickets in one week will be present on both sides. People who want a stricter test should filter the test rows to December 2024 and accept a smaller sample (about 5,400 tickets).

## How labels were obtained

Most labels come from the resolution code that the agent picked when closing the ticket, translated to our taxonomy through a mapping table per customer. A further 85,000 tickets were labeled by our own annotators under edition 3 of the ticket labeling guidelines, and those override the mapped code. The column `label_source` tells them apart (`mapped` or `annotated`).

In the annotated part, two annotators labeled the same ticket in 8,500 cases, and Cohen's kappa over those was 0.77. We do not have an agreement figure for mapped labels. A hand check of 1,000 of them found 93 that an annotator would have labeled differently, so assume label noise of around 9% there.

## Class balance

The distribution has a long tail. `delivery.status` is the largest label with 14.8% of all tickets, followed by `return.request` with 9.6% and `delivery.late` with 8.8%. At the other end, `customs.document_request` has only 3,400 tickets, or 0.11%, nearly all from Norrland Freight. Six labels have fewer than 10,000 tickets. No resampling has been applied in the files; whoever trains on them decides about weighting.

## Missing values

| Column | Missing |
|---|---|
| `subject` | 4.6% |
| `customer_tier` | 7.2% |
| `order_reference` | 23.0% |
| `closed_at` | 1.9% |

Chat tickets never have a subject, but the importer filled in the first 60 characters of the chat for Cartavio Retail and not for the others. That is why the subject figure looks lower than you would expect. The tier is missing mainly for Alcor Beauty, which did not have customer tiers before March 2024.

## Deduplication

Exact duplicates were removed after lowercasing and collapsing whitespace. Near duplicates were then found with MinHash over 5-word shingles, and any pair with an estimated Jaccard similarity of 0.90 or more was reduced to its earliest ticket. Together the two passes removed 214,000 tickets. Automatic bounce messages and out-of-office replies were filtered earlier and are not in that count.

## License and access

Use is governed by the data clauses in each customer agreement. All five allow training of models that Quillmere operates; none allows redistribution, and Maple & Finch Grocers also requires that no ticket be shown verbatim in presentations outside the company. Read access is through the group `ds-ticketbank-read`. Requests go to the steward and are normally answered within two working days. Do not copy files to laptops.

Messages were masked before import. The audit on this version found 5 unmasked direct identifiers in a sample of 2,000 tickets, all of them phone numbers written with unusual spacing. They were fixed in the sampled rows only.

## Known issues

- **TB4-02.** Norrland Freight tickets from before October 2022 have creation times in Central European Time, not UTC. The offset is one or two hours, which matters only for hour-of-day features.
- **TB4-05.** About 11,000 Vantis Parcel web form tickets have the form's field names inside the message text ("Order number:", "Your question:"). Models learn to recognize the customer from them.
- **TB4-07.** The mapping for Cartavio Retail sends its code "OTHER-3" to `account.close`, which is wrong for roughly a third of the 6,200 tickets concerned. Filter on `source_code` if this label matters to you.
- **TB4-09.** French tickets were annotated by a single person, so there is no overlap to measure agreement on.

Questions and corrections go to the #ticketbank channel. Please quote the ticket identifier and never paste the message.
