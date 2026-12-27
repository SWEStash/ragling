# A/B test readout: suggested answers at Cartavio Retail

Prepared by Hana Whitcombe and Colm Haverford, May 22, 2026. Discussed with the customer on May 27, 2026.

## Background

Cartavio Retail runs a support desk for the independent sellers on its marketplace. Sellers ask about payouts, returns, listing rules and order status. The test placed an answer suggested by Plover-7B, with its sources, ahead of the queue for a human agent. The same feature had already gone live at another customer, and Cartavio's managers expected a formality.

It was not one.

## Design

| Item | Value |
|---|---|
| Dates | April 13 to May 10, 2026 (28 days) |
| Unit of randomization | seller account |
| Split | 50/50 |
| Primary metric | share of sellers whose first request was resolved with no agent involved within 24 hours |
| Expected baseline | 42% |
| Minimum detectable effect | 1.5 percentage points, absolute |
| Significance level and power | 0.01 two-sided, 90% |
| Required sample | 32,363 sellers per group |

The stricter level and the higher power follow our current standard for tests on customer traffic. One interim look was planned after 14 days with an O'Brien-Fleming boundary. It crossed nothing, and the test went on.

## Results

| Group | Sellers | Resolved with no agent | Share |
|---|---|---|---|
| Control | 33,106 | 13,971 | 42.2% |
| Suggested answers | 33,058 | 14,219 | 43.0% |

The absolute lift is 0.8 percentage points, with a 99% confidence interval from -0.2 to +1.8. The p value is 0.035. **This is not significant at the level we committed to.** The estimate is also about half of the smallest effect we had declared worth having.

The groups are balanced (sample ratio check, p = 0.85).

### By topic

Topics had been registered as a secondary analysis before the start, in two groups:

| Topic | Control | Treatment | Lift (points) | 99% CI |
|---|---|---|---|---|
| Returns and listing rules | 3,702 of 9,480 (39.1%) | 4,037 of 9,515 (42.4%) | +3.4 | +1.5 to +5.2 |
| Payouts and order status | 10,269 of 23,626 (43.5%) | 10,182 of 23,543 (43.2%) | -0.2 | -1.4 to +1.0 |

The pattern makes sense. A question about listing rules has its answer in a document. A question such as "where is my payout" has its answer in a database that the model cannot see, and the best suggestion it can make is a description of the general process.

## Guardrails

| Guardrail | Limit agreed beforehand | Control | Treatment | Verdict |
|---|---|---|---|---|
| Resolved requests reopened within 7 days | no more than +1.0 point | 7.5% | 8.7% | **fail** |
| Median time to an agent, when one is asked for | no more than +10% | 9 min | 9 min | pass |
| Seller satisfaction, 1 to 5 | no lower than -0.10 | 4.12 | 4.07 | pass |

Reopened requests rose by 1.2 points (99% CI 0.4 to 2.0). Of the 120 reopened cases we read, 77 were about payouts: the seller accepted a generic answer, waited, and came back annoyed.

## Decision

**Do not roll out as tested.** A failed guardrail blocks a launch on its own, whatever the primary metric says.

What was agreed instead, on May 27, 2026: suggested answers are enabled for returns and listing rules only. Payout and order-status questions go straight to an agent. As this version was not the one tested, it launched with a 10% holdout.

## Questions raised in the meeting

**Would the result count under looser rules?** Someone always asks. At a level of 0.05 the p value would pass, and the failed guardrail would still stop the launch. We do not choose the level after seeing the data.

**Could we just run it longer?** The test reached its planned size. Extending it because the p value is close is the kind of peeking the rules exist to prevent. A new test with a new sample is fine.

**Why did it work so well elsewhere?** Different users, different questions. The other customer's requests were nearly all about written procedures.

## Next steps

1. Read out the 10% holdout for returns and listing rules after 28 days. Owner: Colm, July 10, 2026.
2. Connect payout status to the assistant through a lookup, and test again. Owner: Cartavio's engineering team with ours; they expect it no earlier than October 2026.
3. Add a topic filter to the standard configuration for new customers, so that the next one starts with documented topics only. Owner: Hana.

## Footnote on data

Accounts belonging to Cartavio's own staff (212) and accounts with automated requests (89) were removed before the groups were compared. Both exclusions were in the plan. A further 31 sellers changed their account number in the middle of the test and are counted in the group they were first assigned to.
