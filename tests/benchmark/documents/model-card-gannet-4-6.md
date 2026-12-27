# Model card: Gannet 4.6

Archive copy. Version 4.6, released March 18, 2025. In service until October 7, 2025. Owner: fraud team, Diego Arriaga.

## Purpose

Gannet 4.6 scores payments for fraud on a scale from 0 to 1000. A graph feature stage describes the links between accounts, cards and devices. Its output goes into 820 gradient-boosted trees together with the details of the payment. The model runs on CPU and was trained on the LedgerGraph release available in January 2025.

Users are payment teams at retailers and carriers. The score drives approval, manual review or decline of a single payment.

## Inputs and limits

Amount, currency, merchant category, channel, account id, card or device token and time are required. Shipping country is optional. Without an account id the request is rejected with an error, and the caller must apply its own rule for guest checkouts.

Payments under $2 are not scored. Links older than 90 days are dropped from the graph. The graph itself is rebuilt once per night, so an account created in the morning has no links until the next day.

## Results on the internal test set

1,800,000 payments with 4,140 confirmed frauds, a rate of 0.23%, split by time. ROC AUC is 0.974 and PR AUC is 0.651.

| Cut-off | Flagged | True fraud | Precision | Recall |
|---|---|---|---|---|
| 700 (review or decline) | 10,763 | 3,229 | 0.300 | 0.780 |
| 900 (decline) | 2,760 | 2,153 | 0.780 | 0.520 |

Results per channel at a score of 700:

| Channel | Payments | Fraud | Flagged | Caught | Precision | Recall |
|---|---|---|---|---|---|---|
| Card not present | 1,150,000 | 3,180 | 8,103 | 2,512 | 0.310 | 0.790 |
| Card present | 430,000 | 410 | 1,116 | 279 | 0.250 | 0.680 |
| Bank transfer | 220,000 | 550 | 1,544 | 438 | 0.284 | 0.796 |

For merchants in their first 30 days, recall is 0.604 and precision is 0.198. For accounts without any link in the graph, recall is 0.655.

At the decline cut-off, 607 good payments were refused. That number was discussed with two retail customers before release, and both preferred it to a longer review queue.

## Decision thresholds

| Score | Default action |
|---|---|
| 900 to 1000 | Decline |
| 700 to 899 | Manual review |
| 0 to 699 | Approve |

Payments of $7,500 or more are sent to review from a score of 600. There is no strict profile in this version. A merchant that wants to decline more has to ask the fraud team for a custom cut-off, and the custom value is reviewed after 30 days.

## Known failure modes

- **Same-day accounts.** Because the graph is rebuilt at night, fraud done within hours of opening an account is judged on the payment details alone. This is the most common reason for a miss.
- **Prepaid cards.** They change tokens often, and every new token starts without history. Honest customers with prepaid cards are reviewed about three times as often as others.
- **Freight deposits.** Large round amounts paid to a new carrier look like fraud. The review queue of one freight customer was 60% deposits in the first month. Adding the carrier to the trusted list solves it.
- **Currency.** Amounts are converted with the rate of the previous day. On days with a sharp move, payments near $7,500 can fall on the wrong side of the rule.
- **Shared addresses.** Parcel lockers and office buildings create links between people who have never met.

## Out of scope

The model does not cover credit risk, identity verification, money laundering or refund abuse. It must not be used to close accounts, or to rank customers by "trust" for marketing. Someone asks for this about once a year.

It is not validated for payments between businesses on invoice terms, where the fraud pattern is a changed bank account and not a stolen card.

## Reasons shown to analysts

The response includes up to three reasons, taken from the features with the largest SHAP values. Names are technical, for example `acct_deg_2h_fraud` for the share of fraud within two hops of the account. Analysts receive a glossary with the review tool. Reasons are produced for every score above 400.

## Monitoring advice

The share of payments with a score above 700 is about 0.6% over all merchants. Check it daily. A sudden fall is as bad as a rise: it usually means that the graph job did not finish and the scores were made without links. In that situation the scores are not wrong in an obvious way, only lower, and nobody complains until the chargebacks arrive.

Precision per week can be read after 45 days. Earlier figures look worse than they are, since reviewers confirm fraud slowly.

## Release checks

Before release, the fraud team compared decisions on the most recent 100,000 payments with those of the version then in service. 1.3% of the decisions differed. An analyst read 200 of the differing cases and agreed with version 4.6 in 131 of them.
