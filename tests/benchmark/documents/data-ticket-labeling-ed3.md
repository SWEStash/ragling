# Support Ticket Labeling Guidelines, Edition 3

Effective February 5, 2024. Issued by Data Governance. Applies to all annotators, in-house and contracted, who label support tickets with the 42-label taxonomy.

## The task

You see one ticket at a time and choose one label. Read the customer's opening message only. Follow-up messages are folded in the tool and should stay that way, because the classifier has to decide when the ticket arrives, before anybody has replied.

Labels have two parts, a group and an intent, as in `delivery.late`. There are nine groups. If you are unsure about the intent but sure about the group, still pick the best intent; there is no "group only" option.

## Rules

1. **One label per ticket.** If a customer asks for several things, choose the main one with the tie-break below.
2. **Label what the customer wants, not what happened.** "My parcel arrived crushed, I want my money back" describes damage, but the request is a refund.
3. **Ignore tone.** Threats to leave, sarcasm, and capital letters do not change the label. `account.close` is only for people who ask to close the account.
4. **Do not look things up.** Work with the text you have. An order number tells you nothing.
5. **Do not guess the customer's company policy.** Whether the return is allowed is somebody else's decision.

### Tie-break

When a message contains two or more requests, use the one the customer mentions first. If the first sentence is only context ("I ordered on Monday"), skip it and start with the first actual request.

### Pairs that people confuse

| If the message says | Use | Not |
|---|---|---|
| wants money back, any reason | `billing.refund` | `return.request` |
| wants to send something back, no word about money | `return.request` | `billing.refund` |
| item broken on arrival | `delivery.damaged` | `product.defect` |
| item broke after use | `product.defect` | `delivery.damaged` |
| tracking has not moved | `delivery.status` | `delivery.lost` |
| tracking has not moved and the customer says it is lost | `delivery.lost` | `delivery.status` |
| charged twice | `billing.duplicate_charge` | `billing.refund` |
| asks for an invoice for customs | `customs.document_request` | `billing.invoice_copy` |

The damaged rule applies even when the customer asks for a replacement.

## Unclear tickets

Use `other.unclear` when the message has no request at all, such as "hello" or a pasted signature. It is not a place for difficult tickets. No more than 5% of your labels in a week should be `other.unclear`; above that, your lead will go through them with you. Empty messages and spam get the skip button, which does not count.

Tickets in a language you do not read are skipped with the reason "language". Machine translation is allowed for Spanish and French if you mark the box "translated".

## Becoming an annotator

New annotators read this document, label the 40 practice tickets with explanations, and then take the qualification set of 100 tickets. You need 80 correct to pass. A second attempt is possible after a day. Someone who fails twice is not invited again for this project.

Expect about 70 tickets per hour after the first week. Speed is reported to your lead but is not a target, and nobody is paid by the ticket.

## Agreement

One ticket in ten is given to two people without telling either. Agreement is measured weekly with Cohen's kappa over all labels.

- The target is 0.75 or better.
- Between 0.65 and 0.75, the lead holds a session on the most confused pairs.
- Below 0.65, labeling stops until the cause is found, and the week's labels are held back.

We do not calculate agreement by label. Many of the rarer ones appear only a few times a week, and the figure would jump around.

## Adjudication

When two annotators disagree, the ticket goes to the label lead, who picks the final label within five business days. The lead can choose a third label. Neither annotator is told automatically, but you can see your own decided tickets under "My disagreements", and reading them is the fastest way to improve.

If you think a decision is wrong, reply in the ticket's thread within the same week. The lead answers once and that is final.

## Personal data

Tickets are masked before you see them, with placeholders such as `[EMAIL]`. If you see a real name, phone number, or address, press "Report" and move on. Do not copy the text anywhere, including chat with your lead.

## Worked examples

> "Hi, order from last Tuesday still says label created. Also can I change the address?"

`delivery.status`. Two requests; the question about the status comes first.

> "I've been charged $84.20 two times!!! Never ordering again."

`billing.duplicate_charge`. The second sentence is tone.

> "The lid was cracked when I opened the box. Send me another one please."

`delivery.damaged`, following the table.

> "Do you ship to Canada"

`info.shipping_options`. No order exists, so nothing in the delivery group fits.

Suggestions for examples are welcome in #labeling-tickets.
