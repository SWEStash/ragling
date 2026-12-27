# Model card: Tern-1 1.9

First published January 28, 2025. Last reviewed July 1, 2026, the day after the model was retired. Version 1.9 is the final version. Owner: forecasting team, Lucia Ferrer.

## Status

Tern-1 was retired on June 30, 2026. No new customer may start on it. The card stays available because past orders were based on its forecasts, and buyers still ask why a number was what it was.

## Intended use

Weekly demand forecasts per item and store, for replenishment planning. The model is a set of gradient-boosted trees, 1,800 in total, running on CPU and trained on ShelfSeries v7. A planner uses the median as the expected sales and the upper quantile to set safety stock.

It fits stable assortments with at least half a year of history. It was never meant for daily staffing or for deciding prices.

## Inputs and limits

| Item | Value |
|---|---|
| Granularity | week, item by store |
| Horizon | 8 weeks |
| History used | up to 104 weeks |
| Minimum history | 26 weeks |
| Quantiles returned | P50 and P90 |
| Known future inputs | price, promotion flag, holiday calendar |

Series with less than 26 weeks of history are rejected with a reason code. They do not get a rough guess. Planners asked for one many times, and we chose to refuse because trees cannot extrapolate from a handful of points.

Negative sales, which come from returns, are clipped to zero before training and before scoring. An item with many returns therefore looks slightly stronger than it is.

## Results on the internal test set

The backtest covers the last 12 weeks of the data, scored over the full horizon. The error measure is WAPE, the sum of absolute errors divided by total sales, on the median. Volume shares add up to 100%, and the overall value is their weighted average.

| Slice | Share of volume | WAPE |
|---|---|---|
| All series | 100% | 19.4% |
| Fast movers | 62% | 14.9% |
| Medium movers | 27% | 22.3% |
| Slow movers | 11% | 37.6% |
| Promoted weeks only | 16% | 27.3% |

Error by distance: 16.1% in weeks 1 and 2, 18.9% in weeks 3 and 4, and 21.3% in weeks 5 to 8. The bias over all series is +1.8%, meaning the model forecasts a little too much. P90 covers 88.1% of the actual values, so safety stock based on it is slightly short.

## Decision thresholds

Whether an order can be placed without a planner depends on the relative spread, (P90 - P50) / P50:

- up to 0.60: order automatically;
- from 0.60 to 1.10: a planner reviews it;
- above 1.10: the forecast is shown for information only, and the planner enters the quantity.

If P50 is below 2 units per week the ratio means nothing. Those series use a fixed minimum stock instead, whatever the spread says. About one series in five falls into this group, though together they are a small part of volume.

## Known failure modes

- **Promotions deeper than anything seen.** Trees return an average of known cases. A 50% discount on an item that never had more than 30% off is forecast as if it were 30%.
- **Trend.** For the same reason, items growing steadily are under-forecast after a few weeks. The model sees recent averages and not the slope.
- **Moving holidays.** Easter is handled with an offset feature that works for most stores. In weeks right before the holiday, errors can still double.
- **Stockouts.** An empty shelf looks like zero demand. If the stock flag is missing, the model learns that nobody wants the item. Check the flag before blaming the forecast.
- **Store closures.** A store that reopens after works is forecast too low for about six weeks.

## Out of scope

Tern-1 does not do daily forecasts. Weekly numbers divided by seven are wrong for every store with a weekend peak. It gives no lower quantile, so it cannot say how bad a bad week might be. It is not a causal model: changing the price input shows what usually happened at that price, not what a price change would cause. It should not be used to set staff targets.

## Questions that still come up

**Why did two stores with equal sales get different orders?** Usually because the spread differed. A store with irregular weeks needs more safety stock for the same median.

**Can I rerun an old forecast?** Yes, for forecasts made with 1.9. The bundle is kept in read-only form and gives the same numbers for the same inputs. For older versions only the stored results exist.

**Is the P90 a maximum?** No. Actual sales were above it in 11.9% of the test weeks. Someone planning a launch around it as a ceiling will run out.

**Why did the forecast change on Monday when nothing happened?** The model was scored each Sunday night with the newest week added. When the oldest week in the history had an unusual peak, its departure could move the result noticeably.
