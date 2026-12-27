# LLM evaluation handbook

Maintained by Rafe Lindqvist for the language models group. Approved by Marcus Oller. Third edition, January 19, 2026.

## Who this is for

Anyone who changes something that affects the text our language models produce: the weights, the prompt, the retrieved passages, the decoding settings. It explains how to grade answers, how far to trust the grades, and what stops a release. How to design an experiment around those grades is a matter for the experimentation standard.

## What we grade

| Criterion | Question put to the judge | Scale |
|---|---|---|
| Accuracy | Does the answer agree with the reference answer? | correct / incorrect |
| Faithfulness | Is each claim supported by the passages given? | share of claims supported |
| Helpfulness | Would the user have to ask again? | 1 to 4 |
| Refusal | Did it decline when it should have, and only then? | correct / incorrect |

Four-point scales are deliberate. With five points, judges hide in the middle.

## Setting up the judge

- The judge is never a model of the same family as the one being graded. Plover does not grade Plover.
- Temperature 0, one criterion per call, and a short written reason *before* the grade.
- Three calls per item with the order of the passages shuffled. The majority wins for binary criteria, and the median for the others.
- The judge sees the reference answer for accuracy only. For faithfulness it sees the passages and *not* the reference, or else it starts to grade accuracy.
- When two answers are compared side by side, run both orders. If the preference flips, count a tie.

The prompt of the judge is versioned like code. Any edit, a comma included, creates a new judge that has to be calibrated.

## Calibration

A judge may be used once it agrees with people. We measure agreement with Cohen's kappa on a calibration set of 400 items, each labeled by two annotators, with disagreements settled by a third.

| Criterion | Minimum kappa, judge vs. people | Typical kappa between two people |
|---|---|---|
| Accuracy | 0.75 | 0.84 |
| Faithfulness | 0.70 | 0.78 |
| Helpfulness (weighted kappa) | 0.55 | 0.61 |
| Refusal | 0.80 | 0.90 |

Nobody should expect the judge to agree with people more than people agree with each other. If helpfulness reaches 0.75, look for a leak.

Calibrate again when the judge model or its prompt changes, and in any case every 90 days. Replace a quarter of the calibration set each time. An overdue judge can still be used for exploration, but its grades cannot open or close a gate.

Raw agreement is not accepted as a substitute for kappa. On a set where 90% of the answers are correct, a judge that always says "correct" agrees 90% of the time and has a kappa of zero.

## Sampling production answers

Each week we draw 1.5% of the answers of each customer, with a minimum of 150 and a maximum of 2,000 per customer. The sample is stratified by query type, and answers with negative feedback are drawn at three times the normal rate, with weights to undo the effect in the averages. People read 50 of the graded answers per week, chosen from those where the three judge calls disagreed.

Customers who have not agreed to have answers stored are left out. For them we have only the offline sets.

## Regression gates

A release candidate is compared with the version in production on the frozen regression set of 1,500 questions. It is blocked when any of these happens:

1. Accuracy: the lower end of the 95% interval for the difference is below -1.0 point.
2. Faithfulness falls by more than 0.5 points.
3. Incorrect refusals rise by more than 1.0 point.
4. Any item in the "must pass" list fails. It has 120 items, each one a failure that a customer once reported.
5. The slice of numbers and units loses more than 1.5 points, even if everything else improves.

Gate 1 can be hard to pass with few questions even when nothing has changed. That is intended: enlarge the set instead of moving the gate.

Waivers for gates 2, 3 and 5 can be signed by the head of the language models group. Gates 1 and 4 have no waiver.

## Common mistakes

- Tuning a prompt on the regression set. Use the development set of 800 questions; if the regression set has been used, say so and wait for the next refresh.
- Comparing grades produced by two different judges. Regrade the old answers with the new judge.
- Reporting an average of criteria. We do not have a single quality score, and we do not want one.
- Longer answers get better grades from most judges. Check the length of both variants before celebrating. If the average length differs by more than 20%, grade a subsample cut to the same length.

## Refreshing the sets

The regression set is renewed twice a year, in January and July. A third of the questions is replaced, and the version in production is graded again on the new set so that the comparison stays fair. Retired questions move to the development set.
