# EXP-351: Tweedie loss for slow-moving items in Tern-2

Owner: Selma Okafor. Reviewer: Lucia Ferrer.
Ran November 17, 2025 to January 16, 2026, with a pause from December 22 to January 2. Report dated January 23, 2026.

## Context

Tern-2 is trained with pinball loss at three quantiles (0.1, 0.5 and 0.9). For an item that sells in one week out of five, the median is zero, and the model learns to say zero. That is right for the median and useless to a planner. The complaints we get about "flat" forecasts nearly always concern such items.

The Tweedie distribution, with a power between 1 and 2, puts a lump of probability at zero and a long tail above it. It is a natural fit for this kind of demand, and it predicts a mean and not a median.

## Hypothesis

Training the central forecast with a Tweedie loss lowers WAPE of slow-moving items by at least 2 points, without raising overall WAPE by more than 0.2 points. Both conditions have to hold.

## Setup

- Control: pinball loss at 0.1, 0.5 and 0.9
- Treatment A: Tweedie loss (power 1.5) for the central forecast, pinball loss for the two outer quantiles
- Treatment B: as A, with power 1.2
- Weekly forecasts, horizon of 13 weeks, 6 rolling origins four weeks apart
- 3 seeds per arm
- 48,000 store-item series picked for the experiment; 19,000 of them count as slow-moving, meaning a sale in fewer than 40% of weeks

WAPE is computed per origin and then averaged. Intervals come from a block bootstrap over stores, because errors within a store move together. The series were chosen to contain plenty of slow items, so levels are not representative and we report differences.

## Results

| Metric, change vs. control | A: power 1.5 | 95% CI | B: power 1.2 | 95% CI |
|---|---|---|---|---|
| WAPE, slow-moving items | -2.3 | -3.4 to -1.2 | -1.5 | -2.5 to -0.5 |
| WAPE, all other items | +0.9 | +0.4 to +1.4 | +0.6 | +0.2 to +1.0 |
| WAPE, all items | +0.6 | +0.2 to +1.0 | +0.4 | +0.1 to +0.7 |
| Bias, all items | +1.8 | +1.1 to +2.5 | +1.2 | +0.6 to +1.8 |

All values are percentage points. A positive bias means over-forecasting.

Slow items improved as we had hoped. The rest got worse, and the rest is where the volume is. Neither treatment meets the second condition.

The bias deserves an explanation. A mean is higher than a median when demand is skewed, so *some* upward shift is what we asked for. However, planners add their own safety stock on top of the central forecast. Lucia estimated that at 1.8 points of extra bias they would order around $140,000 of additional stock per month across the stores in the sample. That is a rough estimate based on average prices.

### The 0.9 quantile

There was a side effect nobody predicted. In arm A, 7% of slow-moving series ended up with a central forecast *above* the 0.9 quantile, since the two are now trained with different losses and nothing keeps them in order. Sorting the outputs hides the symptom. We did not consider that good enough.

## Decision

Not adopted (January 22, 2026). All of Tern-2 keeps pinball loss. We do not regard the idea as dead: Tweedie does what it promises on slow items, and a separate output head for them could keep the gain without charging it to everybody else.

A proposal to route slow items to a second model was rejected in the same meeting. An item changes class several times a year, and planners would see the forecast jump each time.

## Follow-ups

1. Separate Tweedie head for slow-moving items, trained jointly, with a constraint that keeps the quantiles in order. Owner: Selma. Waiting for capacity; not scheduled.
2. Look at *weighting* the pinball loss, which addresses the opposite end, the fast sellers. Owner: Bram Estevez, second quarter of 2026.
3. Agree on one definition of "slow-moving". This report uses sales in fewer than 40% of weeks; the planning team uses 30%, which would have left 14,200 series in the group instead of 19,000. Owner: Lucia.

## Data problems worth recording

Series with a stockout longer than three weeks were left out (1,130 series), because a zero caused by an empty shelf is not demand. Two origins fall in the holiday weeks. Without them the change for all items under arm A is +0.5 points and not +0.6; the conclusion is the same.
