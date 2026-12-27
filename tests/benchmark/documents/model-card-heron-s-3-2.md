# Model card: Heron-S 3.2

Released August 19, 2025. Owned by the language models team. Contact: Marcus Oller.

## What it is for

Heron-S reads a customer support ticket and assigns one of 42 labels. It is a 66 M parameter transformer encoder that runs on CPU, trained on TicketBank v4. Most logistics customers use it as the first step in routing: the label picks the queue, and the queue decides who sees the ticket. It is meant for high-volume desks where a wrong label costs a transfer, not a lost shipment.

Good uses:

- choosing a queue for a new ticket;
- offering an agent three likely labels to pick from;
- counting ticket reasons per week, once at least a few hundred tickets are in the count.

## Inputs and limits

The input is the subject line followed by the body, as plain text. Anything over 256 tokens is cut: the model keeps the first 192 tokens and the last 64, because people tend to put the actual request at the end of a long complaint. HTML and signatures should be stripped before the call. Quoted replies should be stripped too, but we know many mail gateways do not manage it.

Supported languages are English, Spanish and French. A ticket in another language still gets a label, and that label should be ignored. The model has no language check of its own, so the caller has to do it.

The output is a probability for each of the 42 labels, after temperature scaling with T = 1.32. There is no "none of these" label. A ticket that fits nothing gets a flat distribution, which is what the lower threshold below is for.

## Results on the internal test set

The test set holds 62,000 tickets that were labeled by two people, with a third deciding when they disagreed. Channel rows add up to the total. The other rows overlap with them.

| Slice | Tickets | Accuracy | Macro F1 |
|---|---|---|---|
| All | 62,000 | 0.902 | 0.861 |
| Email | 34,000 | 0.914 | 0.874 |
| Web form | 19,000 | 0.905 | 0.866 |
| Chat | 9,000 | 0.850 | 0.797 |
| Spanish | 7,400 | 0.881 | 0.832 |
| Fewer than 12 words | 5,150 | 0.798 | 0.741 |
| Ten rarest labels | 2,900 | 0.731 | 0.702 |

Expected calibration error is 0.021 with 15 equal-width bins. Chat is the weak channel. Chat tickets are short, and the first message is often only a greeting.

## Decision thresholds

The defaults below were picked on validation data and then checked on the test set.

| Top probability | Action |
|---|---|
| 0.78 or more | Route automatically |
| 0.45 to 0.78 | Show the agent the top three labels |
| Below 0.45 | Send to the manual queue |

With these defaults, 71.4% of test tickets are routed automatically, and 96.2% of those go to the right label.

Three labels need more certainty before automatic routing, because a mistake is expensive: Dangerous goods at 0.90, Legal claim at 0.92 and Billing dispute at 0.84. The overrides live in `label_overrides` in the model bundle. If a customer lowers the general threshold, the overrides stay where they are unless they are edited one by one. This surprises people.

We advise against moving the general threshold below 0.70. Under that point, precision falls quickly, and agents stop trusting the labels.

## Known failure modes

- **Missed pickup read as late delivery.** 17% of Missed pickup tickets in the test set are labeled Late delivery. The two share most of their vocabulary, and the difference is often a single phrase about who was waiting for whom.
- **Forwarded threads.** When a ticket contains several older messages, the model may label the oldest one. The 64 tokens kept from the end are then usually someone's signature.
- **Two requests in one ticket.** Heron-S returns one winner. A customer who reports damage and asks for an invoice copy will be labeled for one of them, usually whichever is described at more length.
- **Attachment-only tickets.** With an empty body the model leans on the subject. "See attached" gets a confident Documentation request, which is right about half the time.
- **Mixed languages.** Tickets that switch between English and Spanish inside a sentence lose about four points of accuracy compared with all-Spanish ones.

## Out of scope

Do not use Heron-S to measure sentiment, to set the urgency of a ticket, or to judge the agent who answered it. It was never trained for any of these, and label probability is not a stand-in for urgency: angry tickets are not scored higher. It should also not trigger refunds or any other payment without a person involved.

It is not a safety filter. A Dangerous goods label helps get a ticket to the right desk faster, but the absence of that label says nothing about the shipment.

## Notes for integrators

Labels are returned by stable numeric id as well as by name. Use the id. Names were reworded twice in the 3.x line and may be again. Probabilities from Heron-S and Heron-L are calibrated separately, so a threshold tuned on one must not be copied to the other.
