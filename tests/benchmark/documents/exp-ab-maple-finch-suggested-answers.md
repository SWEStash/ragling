# A/B test readout: suggested answers at Maple & Finch Grocers

Prepared by Owen Tarrant and Colm Haverford, November 7, 2025. Shared with the customer on November 12, 2025.

## What was tested

Store associates at Maple & Finch Grocers write to an internal help desk about procedures: how to book a damaged pallet, when a recalled item must leave the shelf, who signs a late delivery. Until this test, every request waited for a person. In the treatment, Plover-7B proposes an answer with a link to the procedure, and the associate can accept it or ask for a person as before.

We wanted to know whether suggested answers raise the share of requests resolved with no person involved, and whether they do so without sending people away with wrong answers. (Some requests already resolved themselves through the static help page, which is why the control is not at zero.)

## Design

| Item | Value |
|---|---|
| Dates | September 29 to October 19, 2025 (21 days) |
| Unit of randomization | associate account |
| Split | 50/50 |
| Primary metric | share of associates whose first request was resolved with no person involved within 24 hours |
| Expected baseline | 31% |
| Minimum detectable effect | 2.0 percentage points, absolute |
| Significance level and power | 0.05 two-sided, 80% |
| Required sample | 8,536 associates per group |

Only the first request of each associate counts. Associates who write daily would otherwise dominate, and their requests are not independent of one another.

Because associates talk to each other in the break room, we considered randomizing by store. It would have required more stores than the customer has. Contamination would make the effect look smaller, not larger, so we accepted the risk.

## Results

| Group | Associates | Resolved with no person | Share |
|---|---|---|---|
| Control | 9,214 | 2,884 | 31.3% |
| Suggested answers | 9,187 | 3,133 | 34.1% |

The absolute lift is 2.8 percentage points (95% CI 1.5 to 4.2), a relative lift of 9%. The two-sided p value is 0.00005. The split between groups shows no sign of a sample ratio mismatch (p = 0.84).

We looked at the result once, after the last day. The lift was 3.6 points in the first week and 2.4 in the third, so part of it may be novelty. Three weeks are too short to tell.

## Guardrails

| Guardrail | Limit agreed beforehand | Control | Treatment | Verdict |
|---|---|---|---|---|
| Resolved requests reopened within 7 days | no more than +2.0 points | 8.6% | 8.8% | pass |
| Median time to a person, when one is asked for | no more than +10% | 14 min | 13 min | pass |
| Associates who turn suggestions off | below 5% | n/a | 3.2% | pass |

For reopened requests the difference is 0.2 points (95% CI -1.2 to +1.7), so even the upper end is within the limit.

An additional check, not a formal guardrail: the customer's food-safety team read 300 suggested answers about recalls and temperature limits. They found 4 that were incomplete and none that were dangerous. At their request, recall questions still go to a person even when an answer is suggested.

## Decision

**Ship to all stores.** Rollout started November 17, 2025, one region at a time, and was planned to take three weeks. Suggested answers appear for all topics except recalls.

## What we would do differently

- The search index was updated on day 9 with 40 new procedures, for both groups. It should have been frozen. The lift before and after that day is similar (2.9 and 2.7 points), so we do not believe it matters.
- We had no metric for *time saved*. The customer asked for one in the first meeting and again in the last. The number of resolved requests is not what a store manager feels.
- Night-shift associates were 11% of the sample and gained the most: 5.9 points (95% CI 1.9 to 9.9). There are few people at the help desk at night. This was one of nine subgroups we looked at and it was not planned, so it is a lead, not a finding.

## Next steps

1. Hold back 5% of associates until February 27, 2026 to see whether the lift lasts. Owner: Colm.
2. Agree with the customer on a time-saved metric. Owner: Owen, before the end of the year.
3. Use this baseline when planning similar tests, but check it again for each customer. Associates in a grocery chain are not a stand-in for other users.
