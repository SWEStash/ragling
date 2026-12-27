# Model card: Tern-2 2.3

Released April 14, 2026. Owner: forecasting team, Lucia Ferrer. Trained on ShelfSeries v8.

## Summary

Tern-2 forecasts sales per item and store, by day and by week, from one network: a temporal fusion transformer with 21 M parameters, served on GPU. Both outputs come from the same encoder but from separate heads. Daily values do not have to add up to the weekly one, and in practice they differ by 1% to 3%. Use the weekly head for orders and the daily head for delivery slots and fresh goods.

## Intended use

- replenishment orders, weekly;
- fresh and short-life items, daily;
- early warnings on promotions planned at least a week ahead;
- cold starts, with the caution described below.

## Inputs and limits

| Item | Daily head | Weekly head |
|---|---|---|
| Horizon | 28 days | 13 weeks |
| History used | up to 365 days | up to 104 weeks |
| Full-quality history | 56 days or more | 26 weeks or more |
| Quantiles returned | P10, P50, P90 | P10, P50, P90 |

Known future inputs are price, promotion type, discount depth, holidays and planned store closures. Static inputs are category, pack size, store format and region. A missing price is filled with the last known one, and the response carries `price_imputed: true`. Do not ignore that field in promotion planning.

Items with shorter history are accepted. The model leans on the static inputs and marks the result with `cold_start: true`.

## Results on the internal test set

The backtest is made of the last 13 weeks of the data. WAPE is measured on P50. The three mover groups cover all volume. Promoted periods and cold starts overlap with them.

| Slice | Share of volume | WAPE, weekly | WAPE, daily |
|---|---|---|---|
| All series | 100% | 14.8% | 23.7% |
| Fast movers | 65% | 11.2% | 18.9% |
| Medium movers | 25% | 17.6% | 28.2% |
| Slow movers | 10% | 31.0% | 43.5% |
| Promoted periods | 18% | 18.9% | 30.6% |
| Cold starts | 2% | 36.4% | 52.7% |

Bias is -0.6% for the weekly head and +0.4% for the daily one. P90 covers 90.6% of weekly actuals and 89.2% of daily actuals. P10 sits above 10.8% of weekly actuals, close to the 10% it should be.

A daily WAPE that is higher than a weekly one is normal, since noise cancels out inside a week. Please do not present the two side by side to a customer without saying so.

## Decision thresholds

The spread used here is (P90 - P10) / P50. It is wider by construction than a spread built from the median and the upper quantile only.

| Spread | Weekly orders | Daily orders for fresh goods |
|---|---|---|
| Automatic | up to 0.85 | up to 1.05 |
| Planner review | 0.85 to 1.50 | 1.05 to 1.80 |
| Manual quantity | above 1.50 | above 1.80 |

Cold starts always go to a planner, whatever their spread. In the first weeks the network can be sure and wrong at once, because it copies the pattern of a similar item.

## Known failure modes

- **Two promotions at once.** A coupon on top of a multi-buy offer is rare in the data. The network tends to take the stronger effect alone, and sells the combination short by around 20%.
- **Substitution.** When an item is out of stock, its neighbor sells more. Tern-2 looks at one series at a time and reads the jump as real growth, for up to three weeks.
- **Long gaps.** Seasonal items absent for more than 40 weeks return with a forecast that is too flat. Set the season input by hand.
- **Weather.** There is no weather input. Heat waves will be missed on the first day and overestimated once they end.
- **Attention plots.** People read them as explanations. They show where the network looked, and several unrelated patterns give the same forecast.

## Out of scope

Do not use the model for setting prices, for scheduling individual employees, for financial guidance, or for horizons beyond those in the table by feeding forecasts back as history. We tried chaining to 26 weeks: the interval collapses and the result looks far more certain than it is.

Wholesale demand with a few large orders per month is also out. Such series look like slow movers but behave differently, and no head was tuned for them.

## Handling notes

The network was trained on units, not on revenue or weight. Items sold by weight must be converted with the pack size, and an error there scales the forecast directly. For a new store, borrow the region and format of the most similar store, and mark the first eight weeks for review. A planner's correction is stored next to the forecast and never written over it, so accuracy can be measured for both.
