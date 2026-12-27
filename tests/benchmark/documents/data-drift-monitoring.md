# Data Drift Monitoring Guide

Revised June 22, 2026. Maintained by Data Governance together with the dataset stewards.

## Why we watch the data

Real traffic moves away from the data a model was trained on: a customer changes a form, prices rise, a new carrier appears. This guide describes how we compare incoming production data with the training split of the current dataset version. It deals with inputs only. A drift alert says that the data looks different. It does not say that a model has become worse, and plenty of alerts turn out to be harmless.

## Metrics

**PSI (population stability index)** is used for categories and for numbers cut into bins. Numeric features are divided into ten bins with equal counts in the reference data. A bin that is empty on one side is given a share of 0.0001 so that the logarithm exists.

PSI is the sum over bins of (current − reference) × ln(current / reference). A small example with three categories: reference shares of 50%, 30%, and 20% and current shares of 40%, 35%, and 25% give 0.022 + 0.008 + 0.011 = 0.041, which is far below every limit used here.

**KS (Kolmogorov-Smirnov statistic)** is used for continuous features that should not be binned. We look at the statistic, the largest distance between the two cumulative distributions, and not at the p-value. With hundreds of thousands of rows, every difference is significant.

For text we do not compare words. We compute PSI on language, length, channel, and the predicted label or topic.

## Thresholds and cadence

| Dataset | Features watched | PSI warning | PSI alert | KS alert | Runs |
|---|---|---|---|---|---|
| TicketBank | 9 | 0.12 | 0.20 | 0.08 | weekly, Monday |
| ShelfSeries | 14 | 0.15 | 0.30 | 0.12 | weekly, Wednesday |
| LedgerGraph | 37 | 0.08 | 0.15 | 0.05 | daily, 6:00 a.m. Denver time |
| DocPairs | 6 | 0.10 | 0.25 | 0.10 | monthly, first business day |

LedgerGraph has the tightest limits because fraudsters adapt on purpose, and the shift is often confined to one or two features. ShelfSeries has the loosest since retail demand is never still.

The current window is the seven days before the run for TicketBank and ShelfSeries, 24 hours for LedgerGraph, and the calendar month for DocPairs. A window with fewer than 5,000 rows is not evaluated; it is joined with the following one.

The metrics are calculated for the whole dataset and for each customer. The thresholds are the same at both levels, but only the whole-dataset result triggers an escalation. Customer results appear in the report.

## Seasonal exceptions

From November 15 to January 5, ShelfSeries is compared with the same weeks of the previous year and not with the training split. Otherwise every holiday season sets off all the alarms. For TicketBank there is no such exception, and a rise in delivery tickets in December is expected. Note it and close the alert.

Planned changes can be announced. If a customer tells us about a new form or a new payment method, the steward enters it in the change calendar, and alerts for that customer are muted for up to 21 days.

## Escalation

1. **Warning.** Shown in the weekly report. The steward reads it, and nothing else is required.
2. **Alert.** The steward is notified and has two business days to write down a cause, even if the cause is "unknown". For LedgerGraph the limit is four hours during the working day.
3. **Second alert in a row for the same feature.** The lead of the team that uses the dataset joins, and a sample of 200 recent records is read by a person. Reading beats plotting.
4. **Third in a row.** Beatrice Nolan calls a meeting within five business days, and it ends in one of three decisions: accept the new situation and reset the reference, correct the incoming data, or start a new dataset version.

Only the meeting in step 4 can reset the reference. Resetting it earlier makes the alert vanish and the problem stay.

Counting starts again after a run without an alert. A muted run does not count in either direction.

## What usually causes an alert

From the 64 alerts closed in the twelve months to May 2026:

| Cause | Alerts |
|---|---|
| Change in a customer's form, export, or system | 27 |
| Season or campaign | 15 |
| Fault in our own import | 11 |
| Real change in behavior | 8 |
| Never explained | 3 |

Look at the customer's systems and our import first. Together they account for more than half.

## Practical advice

- Check the share of missing values before the distribution. A feature that is suddenly 30% null will show a high PSI, and the cause is trivial.
- One feature in alert is a clue; six at the same time are nearly always a broken join.
- Do not add PSI values across features. The sum has no meaning.
- Do not compare the PSI values of two features that have different numbers of bins.

## Adding a feature

Send the name, type, and reason to the steward. The feature is observed for eight runs without alerts, and the steward looks at the usual range before setting it live with the thresholds of its dataset. We do not keep thresholds for single features. We tried it for a year, and nobody could remember why any of them had been chosen.

## Contact

Ask in #data-drift. The reports of the past 24 months are in the monitoring folder of each dataset.
