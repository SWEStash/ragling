# Forecast evaluation guide

Forecasting team. Editors: Selma Okafor and Bram Estevez. Approved by Lucia Ferrer. Edition of February 9, 2026.

## Purpose

Two people evaluating the same forecast should get the same number. In 2025 they frequently did not, because one averaged errors over items and the other over units, or because one started the backtest in a holiday week. This guide fixes the choices.

## Metrics

**WAPE** is the primary metric: the sum of absolute errors divided by the sum of actual sales, over all series and periods in scope. Sum first, divide once. The average of per-item WAPE values is a different quantity, and slow items blow it up.

**Pinball loss** measures the quantile forecasts. We compute it at 0.1, 0.5 and 0.9, divide it by the average sales of the series, and report the mean of the three as well as each one. Next to it goes the *coverage* of the interval between 0.1 and 0.9, which should be close to 80%. Between 76% and 84% is acceptable.

**Bias** is the sum of forecast minus actual, divided by the sum of actual sales. Positive means that we forecast too much. The tolerance is 3% in either direction at store-department level. A model that beats its rival on WAPE and is outside the tolerance on bias is not a candidate for release.

We do not use MAPE. It is undefined when sales are zero, which for some customers is a third of all item-weeks, and it rewards forecasts that are too low. If a contract demands it, compute it for the contract and leave it out of the comparison of models.

## Backtest windows

| | Weekly forecasts | Daily forecasts |
|---|---|---|
| Rolling origins | 8 | 6 |
| Distance between origins | 4 weeks | 2 weeks |
| Horizon | 13 weeks | 28 days |
| Minimum history before the first origin | 104 weeks | 400 days |
| Gap between last training day and origin | 1 week | 2 days |

The gap imitates reality: sales data arrive late and are corrected for a few days. A backtest without the gap looks better than the model will ever do in production.

At least one weekly origin must have the last week of November within its horizon. If the calendar does not allow for it, add a ninth origin; do not drop an ordinary one to make room.

Models are trained again at each origin. For daily forecasts it is acceptable to train at the first, third and fifth origin only, and to say so.

## Aggregation levels

Report three levels, always in this order:

1. **Store-item**, the level at which orders are placed. Decisions between models are made here.
2. **Store-department**, the level at which bias is checked.
3. **Region-item**, which is what distribution centers use.

Errors cancel as you go up, so WAPE falls. A figure without its level is meaningless. Forecasts are produced at store-item level and added up; we do not reconcile them with a separate top-level forecast.

By default all stores have the same importance per unit sold. Do not weight by revenue unless the customer plans in dollars.

## Baselines

Every report includes two baselines:

- **Seasonal naive**: the same week of the previous year for weekly forecasts, the same weekday of the previous week for daily ones.
- **The version in production**, trained again on the same windows. Copying its numbers from an old report is not allowed.

Items with less than 52 weeks of history have no seasonal naive forecast. Use the average of the last 4 weeks for them and state their share.

A new model has to beat the seasonal naive forecast by at least 15% in relative WAPE on every customer in the evaluation. We added this rule after a candidate with an excellent average turned out to lose to last year's sales at one customer.

## What to exclude, and what to keep

| Situation | Treatment |
|---|---|
| Stockout of 3 or more consecutive days | exclude those days from the error, keep the series |
| Store closed for the whole period | exclude |
| Promotion | keep, and report as a separate slice |
| New store, under 13 weeks | exclude from the headline, report separately |
| Returns that make sales negative | set to zero |

If the exclusions add up to more than 5% of units, stop and find out why before going on.

## Confidence intervals

Use a block bootstrap over stores with 2,000 resamples. Resampling individual series ignores the fact that all the items in a store have a bad week together, and gives intervals that are far too narrow. With fewer than 30 stores, show the result per store and do not compute an interval.

## Reporting template

One table per granularity, with a row for each model and baseline and a column for WAPE, bias, mean pinball loss and coverage, at store-item level; the other two levels go in the appendix. Below it, one paragraph on the worst customer and one on the worst department. Averages are for the headline. The worst case is for the discussion.
