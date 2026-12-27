# Experimentation standard, version 3

**Version 3.0. In force from March 2, 2026.**
Owner: Hana Whitcombe, experimentation lead. Approved by Tomas Wilk on February 20, 2026.

Experiments whose plan was approved before March 2, 2026 finish under the rules they started with.

## Scope

All comparisons used to decide a change to a Quillmere model, its training recipe, its retrieval or serving configuration, or a feature seen by customers. Offline experiments compare variants on stored data; online tests compare them on live traffic. Notebook exploration is exempt until somebody wants to decide something with it.

## The plan

Register the plan in the experiment tracker before the first run. It must contain the hypothesis with its smallest effect of interest, exactly one primary metric, the arms, the sample size calculation, the guardrails and the analysis. The tracker stamps the time, and the stamp is what "registered beforehand" means in this company.

Plans are reviewed by one member of the experimentation group. Expect an answer within two working days.

For a claim that something is *not worse* (quantization, a cheaper reranker, a smaller model), register a non-inferiority margin. The change passes when the whole confidence interval lies on the right side of the margin.

## Statistical requirements

| Requirement | Offline experiments | Online tests |
|---|---|---|
| Significance level | 0.05, two-sided | 0.01, two-sided |
| Power | 80% | 90% |
| Minimum duration | n/a | 14 full days |
| Maximum duration | n/a | 56 days |
| Primary comparisons, several treatments | Holm | Holm |
| Secondary metrics | Benjamini-Hochberg, false discovery rate 10% | Benjamini-Hochberg, false discovery rate 10% |
| Confidence interval to report | 95% | 99% |

The online level is strict because we run many tests with small expected effects, and in the past too many launches faded away once they were live.

### Seeds

| What is trained | Seeds per arm |
|---|---|
| Models with fewer than 1 B parameters, including tree ensembles | 5 |
| Models with 1 B parameters or more, full or adapter training | 3 |
| Nothing is trained (quantization, prompts, retrieval settings) | 1 run, uncertainty from the evaluation sample |

Where training data is sampled, each seed also draws its own sample. Seeds are paired across arms.

### Interim looks

Online tests may have at most two interim looks, registered in the plan, using O'Brien-Fleming boundaries. The first may not take place before day 7. Crossing the boundary for success does not end a test before the minimum duration; crossing the boundary for harm does, at once.

Any look that was not registered turns the test into an exploratory one. This includes a look at a dashboard by a manager, which has happened. An exploratory result cannot support a launch.

### Sample ratio

Test the group sizes against the planned split. With p below 0.001 the test is invalid until the cause has been found.

## Guardrails

Every online test has at least three guardrails with limits set beforehand. One must measure whether the outcome lasts, for instance requests reopened within 7 days. A failed guardrail blocks the launch regardless of the primary metric. Only the VP of engineering can override it, in writing.

## Holdouts

After a launch, keep 2% to 10% of the units without the change for at least 28 days. Changes to prompts are exempt.

## Reporting

- The report is due 10 working days after the last run or the last day of traffic.
- State results as differences with intervals. Levels may be given when the sample is described and the reader is told that it is not the official evaluation set.
- Name everything that was not registered, and say that it is exploratory.
- Attach the seeds, the configuration and the tracker link.

## Subgroups

Up to four subgroups may be registered as secondary analyses. They can narrow a launch ("only for returns") but cannot justify one when the primary metric shows harm. A version launched for a subgroup needs a holdout, because that version was never tested as such.

## Exceptions

Write to the experimentation group with the rule, the reason and what you will do instead. Exceptions are listed in the tracker, where everyone can see them, and expire after 90 days. Three kinds are granted routinely:

1. Fewer seeds when an arm needs more than 5,000 GPU hours.
2. A shorter test when the change repairs a defect that is hurting customers.
3. A significance level of 0.05 for customers with fewer than 10,000 active accounts. The interval is then reported at 95%.

Requests to change the primary metric after the start are not granted.

## Who to ask

Hana Whitcombe for the rules, Colm Haverford for the sample size calculator, and the `#experiments` channel for everything else. Office hours are on Tuesdays at 2:00 p.m. Denver time.
