# Fairness and bias testing standard

Document FBT-02, version 1.2, in force since April 6, 2026. Owner: Priya Raman. Contact for test sets: Beatrice Nolan.

## Why we test logistics models for bias

Few of our models decide about people directly. They still treat people differently. A fraud score that is harsher on new accounts delays orders for students and recent immigrants. A forecast that is worse for small stores leaves their neighborhoods with emptier shelves. This standard says which differences we measure, how large they may be, and what happens when one is too large.

It applies to Tier 1 and Tier 2 models at every release and every renewal. The tiers are defined in the release policy.

## Groups

We compare groups that can be formed without collecting new personal data. We never infer race, religion or health, not even for testing.

| Model family | Groups compared |
|---|---|
| Gannet | account age (under 90 days, older); billing country same as or different from shipping country; prepaid and other cards |
| Heron | writing by native and non-native English speakers; tickets from mobile and desktop; large and small shippers |
| Tern | store size in three bands; median household income of the store's ZIP code in four bands; urban and rural |
| Plover | questions by native and non-native English speakers; long and short questions |

Native and non-native writing is judged by two annotators on a sample, never by a classifier. Where they disagree a third one decides.

A slice with fewer than 400 labeled records is reported but not judged against a limit. If the same slice stays below that size for two releases in a row, the owner must propose a way to collect more, or explain why it cannot be done.

## Metrics and limits

| Model family | Metric | Limit |
|---|---|---|
| Gannet | ratio of false positive rates, worse group over better group | 1.25 |
| Gannet | gap in recall | 0.06 |
| Heron | gap in macro recall | 0.05 |
| Tern | gap in signed forecast bias, in percentage points | 4.0 |
| Plover | gap in share of answers judged correct | 0.08 |

The threshold used for Gannet is the one in service for the customer, not a common one. A model can be fair at one threshold and unfair at another.

For every figure we compute a 95% bootstrap interval with 2,000 resamples. The limit is exceeded when the point estimate is above it. If only the upper end of the interval is above it, the result is "watch": the release may go ahead, and the slice is measured again after 60 days.

Combinations of two groups are tested for Gannet only, and only where both parts have at least 1,000 records.

## Procedure

1. The model owner runs the fairness suite on the same evaluation set used for the release request.
2. Responsible AI repeats the run for one slice picked at random. A difference of more than 0.01 between the two runs stops the review until it is explained.
3. The report lists every slice, including those that were too small, with counts.
4. A person outside the owning team reads the report and writes one paragraph on what a customer would notice.

Fixing a gap by lowering quality for the better group is not accepted. If the overall metric drops by more than one point as a result of a mitigation, the council decides between the two versions.

## When a limit is exceeded

The version is not released. The owner has three ways forward: retrain with a mitigation, restrict the use so that the affected group is not touched, or ask for an exception.

### Exceptions

- Only the model council can grant one, and never by written vote.
- It names the model version, the slice, the measured value and the mitigation under way.
- It lasts 180 days at most and cannot be renewed. A new version that still exceeds the limit starts from the beginning.
- It has an identifier of the form FX-year-number and is listed on the public page for customers.
- It ends early if the owner misses a milestone written into it.

No exception is possible for the false positive ratio of Gannet. That limit protects shoppers who have no contract with us and nobody to call.

## Monitoring after release

Limits also apply in service. The suite runs on labeled production samples every quarter for Tier 2 and every month for Tier 1. A model that exceeds a limit in two consecutive runs is handled as a SEV-3 incident, opened by responsible AI and assigned to the owning team.

Labels arrive late for fraud. For Gannet, the monthly run therefore looks at the month before last.

## Known weaknesses

The income bands for Tern describe the ZIP code around a store, not the people who shop there. In dense cities the two have little to do with each other. We keep the metric because it has found real problems in suburban chains, and we ask readers not to over-interpret it downtown.

Annotators agree on native and non-native writing in about 83% of cases. Small gaps in those slices are partly noise. This is one reason for the "watch" status.

We have no good test for harm caused by a refusal to answer. Plover may decline more often for unusual phrasing, and a refusal currently counts as an incorrect answer, which is crude. A better measure is planned for the next version of this standard.
