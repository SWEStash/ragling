# Support Ticket Labeling Guidelines, Edition 4

Effective January 12, 2026. Issued by Data Governance. These are the rules for labeling support tickets with the 42-label taxonomy, for all customers and all three languages (English, Spanish, French).

## What you label

Each ticket gets a primary label and, if needed, one secondary label. Read the customer's first three messages. Many chats start with "hi" and "I have a problem", and the request only appears in the third line. Messages after the third are hidden.

Agent replies are never shown. If a customer quotes an agent, treat the quote as context.

## Choosing the primary label

Ask yourself: if we could solve only one thing for this person today, which one matters most? When a ticket has more than one request, take the one whose group is highest in this list, wherever it is in the text:

1. Safety (leaking battery, spoiled food, injury)
2. Payment problems
3. Delivery
4. Returns and exchanges
5. Account
6. Information

Within the same group, take the request that stops the customer from using what they bought. If it is still a tie, take the later one in the text, since people often reach the real point at the end.

### Secondary label

Add a secondary label only if a different team would have to act on it. "Where is my parcel, and can you also resend the invoice" has two teams, so it gets two labels. "Where is my parcel, it is late" has one. Never use more than one secondary label, and never use `other.unclear` as one.

## Decisions for common cases

| Situation | Primary label |
|---|---|
| Damaged on arrival, customer wants a replacement or to send it back | `return.damaged_item` |
| Damaged on arrival, customer only reports it or wants compensation from the carrier | `delivery.damaged` |
| Wants money back and still has the item | `return.request` |
| Wants money back, item never arrived | `delivery.lost` |
| Wants money back, already returned the item | `billing.refund` |
| Tracking has not moved for less than 7 days | `delivery.status` |
| Tracking has not moved for 7 days or more | `delivery.late` |
| Charged twice | `billing.duplicate_charge` |
| Asks for customs papers, including the invoice for customs | `customs.document_request` |
| Password reset does not work | `account.access` |

If the number of days is not stated, assume fewer than seven.

Tone is still not a label. A furious person asking where the parcel is gets `delivery.status`.

## Unclear, spam, and language

`other.unclear` is for tickets with no request in the first three messages. The limit is 2% of your labels per week. Before using it, check whether the group is at least recognizable; if so, use the `general` intent of that group.

Spam and empty tickets are skipped. Tickets are given only to people who are fluent in the language. Machine translation is not allowed, not even to check a word: we found that it turned "remboursement" cases into returns. If the queue gives you a language you do not read, skip it and tell your lead.

## Qualification

After training you label a qualification set of 100 tickets, 30 of which are deliberately difficult. The pass mark is 90. There is one repeat, with a different set, after at least three days. Everyone takes a shorter check of 40 tickets every six months; the mark for that is 36.

## Agreement targets

Two people independently label 20% of all tickets. Every Monday we calculate Cohen's kappa for the primary label.

| Measure | Target | If missed |
|---|---|---|
| Kappa over all labels, weekly | 0.82 | group session within the same week |
| Kappa for any label with 50 or more double-labeled tickets in the month | 0.70 | the rule for that label is rewritten |
| Kappa by language, monthly | 0.78 | language lead reviews 200 tickets |
| Share of tickets where both agree on having a secondary label | 85% | noted, no action |

If the overall kappa is below 0.72 in any week, labeling is paused, and that week's labels are not released until they have been reviewed.

## Adjudication

Disagreements on the primary label go to a pair of adjudicators, not to one person. They decide within three business days. When the two adjudicators do not agree with each other, the ticket is discarded and does not go into any dataset. We lose around 0.4% of tickets this way and prefer that to forcing a label. Disagreement on the secondary label only is settled by dropping it.

Annotators receive a weekly list of their overturned tickets with a one-line reason.

## Personal data and well-being

Report unmasked personal data with the "Report" button and do not copy it. If a ticket describes an injury or a threat, use the red flag; a person at the customer is told within the hour, and you may stop for a while. You do not need to ask.

## Examples

> "hello" / "are you there" / "the toaster sparks when I plug it in, also you billed me twice"

Primary `product.safety`, secondary `billing.duplicate_charge`. Safety comes before payment.

> "Mug arrived broken. Please send a new one."

`return.damaged_item`, no secondary label.

> "I need to change my email, and the package has said 'in transit' since the 2nd, today is the 12th."

Primary `delivery.late` (ten days), secondary `account.update`.

Questions go to #labeling-tickets. The leads collect them and publish answers on Fridays.
