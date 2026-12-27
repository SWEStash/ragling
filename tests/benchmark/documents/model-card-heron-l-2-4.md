# Model card: Heron-L 2.4

Released November 12, 2025. Owned by the language models team. Contact: Marcus Oller.

## What it is for

Heron-L does the same job as its smaller sibling, one of 42 labels for a support ticket, with more capacity: 304 M parameters, a transformer encoder served on GPU. This version was trained on TicketBank v4, plus a small set of German tickets labeled separately. Pick it when tickets are long, when they arrive in German, or when the rare labels matter more than the bill.

Typical deployments route claims desks and freight exceptions. A few customers run it overnight over old tickets to correct labels before reporting.

## Inputs and limits

Subject and body, plain text, up to 512 tokens. Longer tickets are cut to the first 384 tokens plus the last 128. Languages: English, Spanish, French and German. German was added with fewer training examples than the others, so watch it during the first weeks of a rollout.

Outputs:

- a probability per label, temperature scaled with T = 1.18;
- an optional second label, returned only when its probability is 0.30 or higher.

The second label exists because one ticket in nine carries two requests. It is off by default. Turn it on with `return_secondary: true`. It never changes the first label.

## Results on the internal test set

62,000 tickets with double-checked labels, collected for our model tests and separate from the TicketBank test split. Email, web form and chat add up to the total. Other rows overlap.

| Slice | Tickets | Accuracy | Macro F1 |
|---|---|---|---|
| All | 62,000 | 0.931 | 0.904 |
| Email | 34,000 | 0.940 | 0.915 |
| Web form | 19,000 | 0.933 | 0.907 |
| Chat | 9,000 | 0.893 | 0.858 |
| Spanish | 7,400 | 0.920 | 0.889 |
| Fewer than 12 words | 5,150 | 0.836 | 0.790 |
| Ten rarest labels | 2,900 | 0.803 | 0.781 |

Expected calibration error: 0.014, 15 equal-width bins. A German check was run outside this set, on 1,850 tickets supplied by one freight customer. Accuracy there was 0.889. Treat that figure as a hint, since a single customer's tickets are more uniform than real traffic.

## Decision thresholds

| Top probability | Action |
|---|---|
| 0.72 or more | Route automatically |
| 0.38 to 0.72 | Show the agent the top three labels |
| Below 0.38 | Send to the manual queue |

These settings route 80.6% of the test tickets without a person, at a precision of 96.8%.

Overrides for costly labels: Dangerous goods 0.86, Legal claim 0.88, Billing dispute 0.80. A label with an override that misses it falls back to the top-three view, even if the probability is above the general threshold.

The thresholds are lower than people expect from a larger model. That is a result of calibration and not a sign of doubt. The temperature is closer to 1, and the probabilities spread less.

## Known failure modes

- **Customs hold and Documentation request.** 11% of Customs hold tickets are labeled Documentation request. In many of them the customer is asking for a form because a shipment is held, so annotators disagreed as well.
- **Carrier templates.** Automated notices from carriers are nearly identical in wording, and the model is overconfident on them. One changed template can shift a whole day of tickets to the wrong label at 0.95 or more. Compare daily label counts after a carrier changes its notices.
- **Very long threads.** The middle of the ticket is lost beyond 512 tokens. If the request is buried there, no threshold will catch it.
- **Short chat openers.** "Hi, I need help" is labeled General inquiry with a probability around 0.6. That sends it to an agent with three suggestions, all of them useless. Wait for the second message before calling the model.
- **Copied order tables.** Pasted rows of part numbers push the ticket toward Order change. Remove tables when the gateway allows it.

## Out of scope

- Priority or urgency. The model does not produce such a score.
- Sentiment, and any assessment of employees.
- Languages other than the four listed.
- Automatic payment, refund or claim decisions.
- Text that is not a ticket. Product reviews were tried once for a retail customer and the labels made no sense.

## Fairness review

We compared accuracy between tickets written by fluent and less fluent English writers, using a rater's judgment on 4,000 tickets. The gap was 1.9 points. The release limit for this check is 3 points, so the version passed. No customer-level attributes such as company size enter the model, although names and account tiers appear in some bodies and cannot be fully removed.

## Choosing between the two sizes

Where a desk has fewer than about 2,000 tickets a day in English, the smaller model is normally enough, because the agents see every ticket anyway. The larger one earns its place on rare labels, where its macro F1 is far better, and on long email. Do not mix the two inside one queue. Their probabilities are not on the same scale, so agents would see inconsistent confidence for similar tickets.
