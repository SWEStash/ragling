# Model card: Heron-L 2.1

Archive copy. Version 2.1, released May 21, 2024. In service until January 14, 2025. Owned by the language models team.

## Intended use

Heron-L 2.1 labels support tickets with one of 42 labels. It is a transformer encoder with 304 M parameters, served on GPU. It was trained on the TicketBank release that preceded v4. The expected user is a support desk that already has queues per label and wants most tickets to reach the right one without a dispatcher.

It also serves as a second opinion. Some teams send it only those tickets where rules disagree, and read its label as a tie-breaker.

## Inputs and limits

The input is the subject and body in plain text. The limit is 512 tokens, and longer tickets are cut at the end: only the first 512 tokens are read. Desks with long email threads should put the latest message on top.

English, Spanish and French are supported. German tickets are accepted by the endpoint and usually come back as General inquiry. This is not a German label in any useful sense.

The output is a list of 42 probabilities, calibrated with temperature T = 1.41. One label wins. There is no secondary label in this version, and asking for one returns an error.

## Results on the internal test set

The test set for this version holds 48,000 tickets, all closed before March 2024. The three channel rows add up to the total.

| Slice | Tickets | Accuracy | Macro F1 |
|---|---|---|---|
| All | 48,000 | 0.910 | 0.872 |
| Email | 28,000 | 0.921 | 0.886 |
| Web form | 14,000 | 0.909 | 0.873 |
| Chat | 6,000 | 0.862 | 0.809 |
| Spanish | 5,300 | 0.889 | 0.846 |
| Fewer than 12 words | 3,700 | 0.807 | 0.752 |
| Ten rarest labels | 2,100 | 0.716 | 0.694 |

Expected calibration error is 0.033 with 15 equal-width bins. Before scaling it was 0.071, so do not skip the scaling step when running the weights outside the normal serving path.

## Decision thresholds

| Top probability | Action |
|---|---|
| 0.80 or more | Route automatically |
| 0.50 to 0.80 | Show the agent the top three labels |
| Below 0.50 | Send to the manual queue |

At these values 68.9% of the test tickets are routed without a person, with a precision of 95.7%.

Costly labels have their own minimum: Dangerous goods 0.93, Legal claim 0.95, Billing dispute 0.88. Legal claim is set so high that it is routed automatically only about once in three. The legal desks asked for that.

## Known failure modes

- **Late requests.** Since the end of a long ticket is not read, a request in the last paragraph is lost. In a sample of 500 tickets over the limit, 14% were labeled by their opening complaint and not by what was asked.
- **Damaged goods and Return request.** 19% of Damaged goods tickets are labeled Return request. Customers often describe the damage in one line and the return in five.
- **Rare labels.** Labels with few examples are predicted too seldom. The model prefers the common neighbor, and with a high routing threshold these tickets end up in front of an agent.
- **Accents and encoding.** Tickets from two older gateways arrive with broken accented letters. Spanish accuracy on them drops by roughly six points.
- **Copy-paste of tracking pages.** The words "delivered" and "in transit" in pasted tracking history pull the label toward Late delivery.

## Out of scope

The model is not to be used for urgency, sentiment, staff evaluation, or for approving claims and refunds. It should not be applied to social media posts, whose tone and length are too far from tickets.

It is also not suitable for routing regulated complaints that have a legal response time, unless an agent confirms the label on the same day.

## Fairness review

A rater split 2,500 English tickets into fluent and less fluent writing. Accuracy differed by 2.7 points, against a limit of 3 points. The gap came mostly from Damaged goods, where less fluent writers used the words "broken" and "return" together. We noted it as an item to watch.

## Operating notes

- Thresholds are part of the model bundle. A customer can raise them, and should talk to us before lowering them.
- Watch the share of tickets below 0.50. On the test set it is 9.8%. A steady rise over two weeks usually means a new kind of ticket and not a broken model.
- Label names are in English only. Translate them in the agent's screen and never in the stored record.
- Retrain requests from customers are collected and answered once per quarter. Please include at least 200 examples of the behavior you want changed, with the label you think is right, and say who decided it. Requests without examples are closed.

## Reproducing the table

The evaluation uses the registered bundle with temperature scaling on, batch size 1 and no text cleaning beyond HTML removal. Results from a cleaned copy of the test set are about half a point better and must not be quoted, since live traffic does not get that cleaning.
