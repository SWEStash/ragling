# ShelfSeries v8 Datasheet

Released March 10, 2026 by the forecasting team. Contact: Lucia Ferrer, #shelfseries.

## Summary

Daily unit sales for 871,000 store-product series from 1,905 stores of four retail customers, January 1, 2022 through January 31, 2026. About 1.0 billion rows, with an average series length of 1,150 days. This is the training and test source for the Tern-2 forecasting model. Anyone starting new forecasting work should use it.

| Customer | Stores | Series | Stockout flag available |
|---|---|---|---|
| Cartavio Retail | 861 | 402,000 | 97% of series |
| Maple & Finch Grocers | 512 | 287,000 | 95% of series |
| Alcor Beauty | 298 | 104,000 | 71% of series |
| Dorval Books | 234 | 78,000 | 83% of series |

Overall the stockout flag covers 92% of the series. It is derived from the inventory feed at closing time. A shelf that was empty at noon and refilled at five does not count as a stockout.

## Which series are included

The minimum history is 90 days. That lets in seasonal products, and it also brings many short and noisy series. If you need long histories, filter on `n_days`; roughly 540,000 series have two full years or more.

Dorval Books deserves a warning. A typical bookstore title sells a handful of copies and then stops, and 81% of the days in its series are zeros. Average error measures over all customers will move when these are included. Report by customer.

## Splits

| Split | Dates |
|---|---|
| Training | January 1, 2022 to July 31, 2025 |
| Validation | August 1 to October 31, 2025 |
| Test | November 1, 2025 to January 31, 2026 |

The test window was picked on purpose to include Black Friday, Christmas, and the January returns period, because those are the weeks customers complain about. It is a hard window. Results on it are not comparable with those from any other window.

Series that begin after July 31, 2025 are marked `cold_start = true`. There are 21,700 of them.

## Distribution

- Zero units were sold on 63.1% of the store-product days.
- 26% of the series are smooth or erratic, 43% intermittent, and 31% lumpy.
- The top 5% of the series account for 41% of the units.
- Fresh food is 39% of the units and 10% of the series.

## Missing days

2.1% of the expected days have no record from the store. Nothing is imputed in this release. Every expected day has a row, and a day without a store file has null units and `is_observed = false`. Models and metrics must mask these rows; reading the nulls as zeros is the most frequent mistake we see with this dataset.

List price is missing on 0.9% of the rows and is left null. A second price column, `price_paid`, holds the average price at the register including promotions. It is available from January 2024 on, and only for Cartavio Retail and Maple & Finch Grocers.

## Product changes and duplicates

Using customer replacement tables plus a manual review of 2,600 uncertain cases, 14,300 pairs of old and new product codes were joined. Pack-size changes are joined too, if the content differs by no more than 20%; units are then converted to the newer pack, and the factor is stored in `pack_factor`. Exact duplicate rows were 0.2% of the raw import and are gone.

## License and access

Usage terms are the same for Cartavio Retail, Maple & Finch Grocers, and Alcor Beauty: forecasting models operated by Quillmere, no redistribution. Dorval Books allows use for forecasting until December 31, 2027, after which its rows must be removed unless the contract is renewed. Put that date in your project plan if you intend to depend on them.

Access is through the group `shelf-v8-read`, open to the forecasting and data science teams on request. Other teams need a short written reason. Store names are coded for all customers.

## Known issues

- **SS8-02.** Since May 2025, Cartavio Retail books returns as negative sales on the day of the return. This touches 0.6% of its rows. Clip them to zero for training; keep them when comparing totals.
- **SS8-03.** The promotion flag for Dorval Books covers national campaigns only. Author events and signings, which can sell a hundred copies in an evening, are not marked.
- **SS8-05.** 17 Maple & Finch Grocers stores were closed for remodeling at some point in 2024 or 2025. They appear as observed zeros, not as missing days. The list is in `store_closures.csv`.
- **SS8-07.** For Alcor Beauty, 3,100 series have the category "unassigned" at the second level of the hierarchy. Reconciling forecasts by category will leave a remainder.

## Maintenance

We plan one release per year. Errors found after publication are described here and corrected in the following release; the files of v8 do not change. The checksum list is stored next to the data, and a mismatch means your copy is damaged.
