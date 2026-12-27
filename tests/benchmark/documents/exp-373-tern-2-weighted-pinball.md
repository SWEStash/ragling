# EXP-373: Volume-weighted pinball loss in Tern-2

Owner: Bram Estevez. Reviewers: Lucia Ferrer, Hana Whitcombe.
Ran May 11 to June 19, 2026. Report dated June 26, 2026.

## Context

Pinball loss, as we use it in Tern-2, is computed on series scaled by their own average. An item that sells 2 units a week therefore counts as much as one that sells 900. Our customers count units and dollars. WAPE, the metric we are judged by, does too. Weighting each series in the loss by its volume should bring training closer to what we measure.

The risk is just as plain: weight by volume and the model stops caring about the long tail.

## Hypothesis

Weighting the loss by volume lowers WAPE by at least 0.5 points at store-item level, and WAPE of slow-moving items rises by no more than 1.0 point.

## Setup

| Item | Value |
|---|---|
| Arms | Unweighted pinball (control); full volume weight; square-root weight; full weight capped at 20 times the median |
| Quantiles | 0.1, 0.5, 0.9 in all arms |
| Granularity | Weekly and daily, evaluated separately |
| Weekly backtest | 8 rolling origins, 13-week horizon |
| Daily backtest | 6 rolling origins, 28-day horizon |
| Seeds | 5 per arm |
| Series | 60,000 store-item series sampled for this experiment |
| Slow-moving | sales in fewer than 30% of weeks, 15,400 series |

Volume is the average of the last 52 weeks before each origin. Using the whole history would leak the future into the weights, which is precisely what the first draft of the code did.

## Results: weekly

| Arm | WAPE, all items | 95% CI | WAPE, slow-moving items | 95% CI |
|---|---|---|---|---|
| Full weight | -1.3 | -1.8 to -0.8 | +3.7 | +2.6 to +4.8 |
| Square-root weight | -0.6 | -1.0 to -0.2 | +0.8 | +0.1 to +1.5 |
| Capped weight | -1.1 | -1.6 to -0.6 | +0.7 | 0.0 to +1.4 |

Changes are percentage points against the unweighted control on this sample. Holm's procedure was applied to the three primary comparisons and all three remain significant.

Full weighting wins on the headline and fails the condition on slow items by a wide margin. The capped weight keeps most of the gain. In practice the cap binds for about 4% of series, those that would otherwise take over the gradient.

## Results: daily

It did not work. With the capped weight WAPE changed by -0.2 points (CI -0.7 to +0.3), and the square-root weight gave exactly the same estimate. Bram's explanation is that daily errors on fast sellers are dominated by promotions and weather, which no weighting can teach. We also saw the 0.9 quantile become too narrow: it covered 86% of days with the capped weight against 89% for the control, where 90% is ideal.

## Decision

Adopted on June 25, 2026 for **weekly** forecasts only, with the weight capped at 20 times the median volume. **Daily** forecasts keep the unweighted loss. The two output heads have separate loss terms anyway, so the split costs nothing.

The change goes into the first retraining after August 1, 2026. Lucia asked that customers with contracts tied to forecast bias be told in advance, although bias moved by only -0.2 points (CI -0.5 to +0.1).

## Discussion

Hana asked in review whether a cap of 20 had been tuned on the evaluation data. Partly, yes. We tried 10, 20 and 50 on one earlier origin that is not among the eight, and 20 was best there by a small amount. The 50 cap behaved almost like full weighting; the 10 cap gave up a third of the gain.

There was also a question about combining this with Tweedie loss, which was tried in the winter and not adopted. Combining the two would mean weighting toward fast sellers and changing the loss for slow ones at the same time. It may well work. It should be its own experiment, with its own hypothesis, and not an afterthought to this one.

## Follow-ups

1. Weight by revenue and not by units, for customers who plan in dollars. Owner: Bram, fourth quarter of 2026.
2. Find out why the daily 0.9 quantile narrows. Owner: Selma Okafor.
3. Report WAPE of slow-moving items next to the overall figure in every forecasting experiment from now on. Owner: Lucia, in force since June 29, 2026.

## Small print

Eleven stores that opened less than 52 weeks before the first origin were left out, since they have no volume to weight by. In production, such stores receive the median weight. One seed of the square-root arm ended with a loss of NaN and was run again with the same seed on another node, where it finished normally; we have not found the reason.
