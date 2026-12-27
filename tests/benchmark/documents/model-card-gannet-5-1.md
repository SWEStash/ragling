# Model card: Gannet 5.1

Released June 16, 2026. Owner: fraud team, Diego Arriaga. Trained on LedgerGraph v11.

## Purpose

Gannet gives each payment a fraud score from 0 to 1000. A higher score means a higher risk. The model has two stages: a graph stage that describes how accounts, cards and devices are connected, and 950 gradient-boosted trees that combine those features with the payment itself. It runs on CPU, inside the authorization flow of retail and freight customers.

The score supports a decision to approve, review or decline a payment. It is not a judgment about a person, and support staff must not describe it as one.

## Inputs and limits

Required: amount, currency, merchant category, channel, account id, device or card token, and time. Optional: shipping country, email age, previous disputes. A payment without an account id is still scored, but the graph features are empty and the response contains `graph_coverage: none`.

Amounts are converted to US dollars before scoring. Payments under $1 are not scored, since most of them are card checks made by wallets.

Links older than 180 days are dropped from the graph. A fraud ring that sleeps for longer than that looks new when it wakes up.

## Decision thresholds

| Score | Default action |
|---|---|
| 870 to 1000 | Decline |
| 640 to 869 | Manual review |
| 0 to 639 | Approve |

Two exceptions apply on top of the table. Payments of $5,000 or more go to review from a score of 500. Merchants that choose the strict profile decline from 820. Neither exception is included in the results below.

## Results on the internal test set

The test set is our own, separate from the LedgerGraph test split. It covers 2,400,000 payments, of which 5,040 were confirmed as fraud, a rate of 0.21%. The split is by time, so the model never saw a later payment during training. ROC AUC is 0.987 and PR AUC is 0.742. With so few positives, the second figure is the one to follow.

At the two default cut-offs:

| Cut-off | Flagged | True fraud | Precision | Recall |
|---|---|---|---|---|
| 640 (review or decline) | 12,240 | 4,284 | 0.350 | 0.850 |
| 870 (decline) | 3,600 | 3,024 | 0.840 | 0.600 |

By channel, at 640:

| Channel | Payments | Fraud | Flagged | Caught | Precision | Recall |
|---|---|---|---|---|---|---|
| Card not present | 1,500,000 | 3,900 | 9,317 | 3,354 | 0.360 | 0.860 |
| Card present | 620,000 | 480 | 1,200 | 360 | 0.300 | 0.750 |
| Bank transfer | 280,000 | 660 | 1,723 | 570 | 0.331 | 0.864 |

Two slices that need care: merchants in their first 30 days, with a recall of 0.712 and a precision of 0.241, and accounts with no links in the graph, with a recall of 0.768.

In plain terms, at the decline cut-off 576 good payments out of almost 2.4 million were refused. At the review cut-off, an analyst looks at about three payments to find one case of fraud.

## Known failure modes

- **Shared devices.** Warehouses and internet cafes put many honest accounts on one device. The graph stage reads this as a ring. Customers can register a shared device, which removes it from the links.
- **Refund abuse.** The labels come from chargebacks and confirmed takeovers. A real customer who lies about a missing parcel leaves no such trace, and Gannet does not detect it.
- **Seasonal peaks.** During late November, honest buyers behave oddly: new addresses, large baskets, several cards. The share of payments sent to review goes up by around 40% while fraud stays level.
- **Slow bank transfers.** A transfer reported as fraud after more than two months arrives too late for the labels. True recall for this channel is probably a little lower than shown.
- **Test payments.** Merchants that test their checkout with live cards collect high scores on their own account.

## Out of scope

Credit decisions, identity checks, blocking an account for good, and insurance claims. Also anti-money-laundering reports: the patterns are different, amounts are often split on purpose, and Gannet has never been validated for them. A decline concerns one payment only. Closing an account needs evidence gathered by a person.

## Explanations given to analysts

Each score comes with up to four reasons, built from SHAP values grouped into families such as velocity, amount, device links and merchant history. Reasons are ordered by weight. They describe the model and not the facts, so an analyst who writes "device linked to fraud" in a case file must first open the link and check it. For scores under 300 no reasons are returned.

## Monitoring advice

Look at the share of payments above 640 per merchant and per day. A normal value over all merchants is close to 0.5%. If it doubles, look first for a missing field, then for a campaign, and only then for fraud. Labels mature slowly, so precision for any week should be read no sooner than 60 days later.
