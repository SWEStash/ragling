# LedgerGraph v11 Datasheet

*Released May 19, 2026. Owner: fraud team (Diego Arriaga). Classification: restricted.*

LedgerGraph is a graph of card and account payments with fraud labels. It feeds the Gannet fraud scoring model and nothing else: the customer agreements name fraud prevention as the only permitted purpose.

## Structure

Nodes are accounts, cards, devices, and merchants. Edges connect the ones that appeared together in a payment, and they carry the transaction's time, amount in US dollars, channel, and authorization result.

| Element | Count |
|---|---|
| Transactions | 186.0 million |
| Accounts | 9.4 million |
| Cards | 12.1 million |
| Devices | 6.8 million |
| Merchants | 41,200 |
| Edges | 512 million |

A transaction produces up to three edges (account to card, card to merchant, account to device). Guest checkouts have no account node, and that is why there are fewer than three edges per transaction on average.

## Sources and period

Payments were made between April 1, 2024 and March 31, 2026. Four customers contribute: Cartavio Retail with 88.4 million transactions, Ebro Parts with 41.2 million, Vantis Parcel with 36.9 million, and Norrland Freight with 19.5 million. Business-to-business payments, mostly from Ebro Parts and Norrland Freight, have a median amount of $312 against $46 for consumer payments. Amount features that ignore this will simply learn the customer.

## Labels

A transaction is positive if it received a chargeback with a fraud reason code, or if the customer's review team confirmed fraud by hand. Disputes about quality or late delivery are negative. The label column is `is_fraud`; the origin is in `label_origin` with the values `chargeback` and `manual`. Of all positives, 83% come from chargebacks.

Chargebacks arrive late. Labels were frozen on May 15, 2026, 45 days after the last transaction. From older cohorts we estimate that 6% of the fraud in the final month had not been reported by then. The most recent weeks look slightly cleaner than they are.

## Splits and class balance

Splits follow time, and no account is shuffled between them. The same account can be in train and in test, as it would be in real use.

| Split | Period | Transactions | Fraud | Rate |
|---|---|---|---|---|
| Train | April 2024 to November 2025 | 152.6 million | 656,200 | 0.43% |
| Validation | December 2025 to January 2026 | 17.9 million | 69,800 | 0.39% |
| Test | February to March 2026 | 15.5 million | 55,800 | 0.36% |

In total there are 781,800 fraudulent transactions, a rate of 0.42%. By amount the share is higher, 1.1% of the dollars, since fraudsters rarely bother with small baskets. Rates by customer range from 0.09% at Norrland Freight to 0.61% at Cartavio Retail.

Files are not downsampled. If you sample negatives for training, keep the sampling factor with your experiment so that scores can be recalibrated.

When computing graph features, use only edges older than the transaction being scored. The helper view `edges_asof` does this. Joining on the full edge table leaks the future, and the offline results will look wonderful.

## Missing values

- Device fingerprint: 11.8% missing, because browsers that block scripts do not send one. Missingness is informative, with a fraud rate more than twice the average, so keep it as a category.
- Billing postal code: 3.5% missing, almost all guest checkouts.
- Merchant category: 0.7% missing.
- IP country: 5.2% missing. All Norrland Freight payments before September 2024 are in this group.

## Duplicates

Payment terminals retry. Several authorizations for the same card, merchant, and amount within 90 seconds were collapsed into one transaction, with the number of attempts in `n_attempts`. This removed 5.3 million records. Two real purchases of the same amount within 90 seconds are merged by this rule as well, which we accept.

## Privacy, license, access

Card and account numbers are replaced by keyed hashes. The key is held by Data Governance and differs between releases, so nodes of v11 cannot be joined to those of an earlier version. There are no names or street addresses.

Access is personal, granted through the group `ledger-v11-restricted`, and must be renewed every quarter by Beatrice Nolan after the fraud lead confirms the need. Queries run inside the restricted workspace; downloads are switched off. Contractors are not eligible. Aggregates with fewer than 20 accounts in a cell may not leave the workspace.

## Known issues

- **LG11-01.** Ebro Parts migrated its payment processor on August 12, 2025. Cards seen before and after the migration have different hashes and look like new cards. Expect a jump in "first use of card" that week.
- **LG11-03.** 2,900 merchant nodes are duplicates that differ only in store number formatting.
- **LG11-04.** Refunds are linked to the original payment for Cartavio Retail and Vantis Parcel only.
- **LG11-08.** Manual fraud confirmations from Norrland Freight have no timestamp, and the transaction date is used in its place.

## Out of scope

Do not use this dataset to score people for anything besides payment fraud, including credit, pricing, or service level. Requests for other purposes will be refused, not discussed.
