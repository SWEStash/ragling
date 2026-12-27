# ShelfSeries v7 Datasheet

Released January 21, 2025 by the forecasting team. Contact: Lucia Ferrer, #shelfseries.

## Purpose

ShelfSeries holds daily unit sales per product and store. The Tern forecasting models are trained and tested on it. It is not a finance source: units are counted at the register, prices are list prices, and nobody has reconciled the totals with the customers' books.

## Size and coverage

| Customer | Stores | Series |
|---|---|---|
| Cartavio Retail | 702 | 318,000 |
| Maple & Finch Grocers | 428 | 221,000 |
| Alcor Beauty | 210 | 73,000 |
| **Total** | **1,340** | **612,000** |

A series is one product in one store. The data runs from January 1, 2021 to November 30, 2024. Few series cover the whole period; the average length is 1,118 days, which gives about 684 million rows. A series needs at least 180 days of history to be included, so seasonal items sold for a single season are mostly absent. We know that hurts Alcor Beauty, where gift sets are a large part of December.

## Fields

Each row has the store and product codes, the date, units sold, list price, a promotion flag, a stockout flag, and the product's category in a three-level hierarchy. Store attributes (region, size band, opening date) are in `stores.parquet`. Weather and local events are not part of the dataset.

The promotion flag comes from the customer's campaign calendar and marks the planned dates. If a store manager started a promotion a day late, the flag is wrong for that day, and we have no way to know.

## Splits

The splits are by date and are the same for all series:

- Training: January 1, 2021 to May 31, 2024
- Validation: June 1 to August 31, 2024
- Test: September 1 to November 30, 2024

Test therefore includes the back-to-school weeks and Black Friday (November 29) but no Christmas. A series that starts after May 31, 2024 can only appear in validation and test. There are 9,400 of those, marked `cold_start = true`, and they should be reported separately.

## Demand profile

Sales at this level are sparse. Zero units were sold on 58.4% of the store-product days. By the usual classification on interval and variation, 31% of the series are smooth or erratic, 42% are intermittent, and 27% are lumpy. The top 5% of the series account for 38% of all units.

There are no classes to balance, but coverage by category is uneven: fresh food makes up 44% of the units and only 12% of the series.

## Missing data and imputation

Of all expected days, 2.7% have no record, usually because a store's nightly file never arrived. Gaps of up to three consecutive days were filled with zero units and marked `imputed = true`. Longer gaps were left out, so the date index of a series can have holes. Drop the imputed rows if you calculate the share of zero days, or it will come out too high; the 58.4% above already leaves them out.

List price is missing on 1.6% of the rows and is carried forward from the last known price. The stockout flag is available for 64% of the series. For the rest we cannot distinguish "nobody wanted it" from "the shelf was empty", and the recorded sales understate the demand. Alcor Beauty provides no stockout information at all.

## Deduplication and product changes

Products get new codes when packaging changes. We joined 8,900 pairs of old and new codes into continuous series, using the customers' own replacement tables. Where both codes were sold on the same day, the units were added. Rows that were exact duplicates, caused by a file being sent twice, amounted to 0.3% of the raw import and were removed.

Pack-size changes were not joined. A six-pack replaced by an eight-pack is two series.

## License and access

The three customer agreements permit training and evaluation of forecasting models. Cartavio Retail treats its store list as confidential, so store names were replaced by codes, and the lookup table stays with the customer's account manager. Anybody in engineering can read the dataset through the group `shelf-read`. Exporting rows out of the company network needs written consent from the customer.

## Known issues

- **SS7-01.** During the store closures of early 2021, 96 Cartavio Retail stores report zeros for up to seven weeks. The stockout flag is not set.
- **SS7-04.** For 41 stores in Arizona the day boundary was computed with the wrong time zone, which moves sales after 11 p.m. to the following day from March to November of each year. The effect is about 1% of daily units.
- **SS7-06.** Promotion dates for Alcor Beauty are missing from January through March 2022.
- **SS7-08.** Weighted goods at Maple & Finch Grocers (produce, deli) are recorded in pounds for some stores and in pieces for others. The field `unit_type` is right in most cases. We found about 1,200 series where it is not and listed them in `unit_type_suspects.csv`.

Corrections are collected for the next release. We do not patch a published version.
