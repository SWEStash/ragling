# Experimentation standard, version 2

**Version 2.0. In force from April 15, 2024.**
Owner: Owen Tarrant, experimentation lead. Approved by Tomas Wilk on April 8, 2024.

## Scope

This standard covers every comparison used to decide a change to a Quillmere model, to its training recipe, or to a feature seen by customers. It applies to offline experiments (one model against another on stored data) and to online tests (two versions on live traffic). Exploratory work in a notebook is exempt, as long as nobody makes a decision with it.

If you are not sure whether your work is exploratory, ask yourself whether you would mention the result in a planning meeting. If so, it is not.

## Before you start

Each experiment gets an EXP number and a one-page plan with:

1. The hypothesis, with the direction and the smallest effect that would matter
2. One primary metric
3. The comparison: control, treatments and what is held constant
4. Sample size and how it was calculated
5. The decision that follows from each possible outcome

One colleague outside the project reviews the plan. The review is meant to take a day, not a week.

## Statistical requirements

| Requirement | Offline experiments | Online tests |
|---|---|---|
| Significance level | 0.05, two-sided | 0.05, two-sided |
| Power | 80% | 80% |
| Minimum duration | n/a | 7 full days |
| Multiple comparisons | Bonferroni | Bonferroni |
| Seeds per arm, when a model is trained | 3 | n/a |

Report a 95% confidence interval for each comparison. A p value alone is not a result.

### Seeds

Train every arm with at least 3 seeds, whatever the size of the model. Use the same three seeds in all arms so that comparisons can be paired. Reporting the best seed is not allowed. Report the average, and mention any seed that behaved oddly.

### Multiple comparisons

When several treatments are compared with one control, divide the significance level by the number of comparisons. The same goes for several primary metrics, although a plan with more than one primary metric will usually be sent back. Secondary metrics need no correction, but they cannot decide anything either.

### Looking at results early

Do not look at the primary metric of an online test before its planned end. Interim looks are not permitted, and dashboards must hide the metric until then. The one exception is safety. Guardrail metrics are monitored daily, and anyone may stop a test that is hurting customers. A test stopped for that reason counts as a failed test. It cannot be reported as inconclusive.

Do not extend a test because the result is "almost" significant.

## Online tests

- Randomize by the unit that experiences the change (an account, a store), not by request.
- Tests run for whole weeks, so that each day of the week is equally represented.
- Check the split. If a chi-squared test of the group sizes gives p below 0.01, stop and find the cause before reading anything else.
- Name at least two guardrail metrics and their limits in the plan.

A customer must agree in writing before its traffic is used. The account manager keeps the agreement.

## Reporting

Write the report within 10 working days after the experiment ends. State the hypothesis as it was in the plan, even when the result makes it look foolish. Negative results are reported in the same way as positive ones, and they get the same amount of attention in the monthly review.

Label anything that was not in the plan as exploratory. Exploratory findings are a reason for the next experiment and never for a launch.

## Decisions

The owner proposes, the reviewers agree or object, and the head of the team decides. Decisions are recorded in the report with their date. If a decision goes against the result, which is permitted, the report says so and says why.

## Exceptions

Requests go to Owen Tarrant. Reasons that have been accepted in the past:

- A model so expensive that three seeds are out of the question. Two seeds were accepted once, with a wider interval.
- A customer with too little traffic to reach the sample size within a quarter. In that case report the interval and call the test inconclusive.

"We are in a hurry" has not been accepted so far.

## Review of this document

This version will be reviewed after two years, or earlier if the experimentation group finds that more than one in ten experiments needs an exception.
