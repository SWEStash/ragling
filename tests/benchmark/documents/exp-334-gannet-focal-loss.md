# EXP-334: Focal loss for class imbalance in Gannet

| | |
|---|---|
| Owner | Teodor Vance |
| Reviewers | Diego Arriaga, Owen Tarrant |
| Dates | August 11 to September 12, 2025 |
| Report | September 19, 2025 |
| Outcome | Rejected |

## Question

Fraud is rare, and most legitimate payments are easy: the model is sure about them within the first hundred trees. Focal loss reduces the weight of examples the model already gets right, by a factor of (1 - p) raised to gamma, so that training concentrates on the hard ones. Does that help Gannet catch more fraud at the same number of false alarms?

**Hypothesis.** Replacing log loss with focal loss raises recall by at least 1.0 point at a false positive rate of 0.5%.

## Setup

We implemented focal loss as a custom objective, with first and second derivatives derived by hand and checked against numerical ones. The second derivative turns negative for some badly misclassified examples; we floored it at 1e-6, because otherwise the leaf values explode.

- Arms: log loss (control), focal loss with gamma 1, 2 and 3
- Same features, graph stage and 950 trees in all arms; learning rate 0.05
- 3 seeds per arm
- Evaluation sample: 2,400,000 payments from eight consecutive weeks after the training period, of which 6,240 were confirmed as fraud (0.26%)

The threshold of each arm was set so that it flags 0.5% of the legitimate payments in the sample, which is 11,969 false positives. Everything below is measured on this sample. The fraud rate here is not an estimate of any customer's rate.

## Results

| Arm | Frauds caught | Recall at 0.5% FPR | Difference (points) | 95% CI | Precision |
|---|---|---|---|---|---|
| Log loss | 3,994 | 64.0% | | | 25.0% |
| Focal, gamma 1 | 4,013 | 64.3% | +0.3 | -0.5 to +1.1 | 25.1% |
| Focal, gamma 2 | 3,932 | 63.0% | -1.0 | -1.9 to -0.1 | 24.7% |
| Focal, gamma 3 | 3,869 | 62.0% | -2.0 | -3.0 to -1.0 | 24.4% |

The counts are averages over seeds, rounded. No arm reaches the target of one additional point. Gamma 1 cannot be told apart from the control, and beyond that recall falls steadily.

### Calibration

This is where it hurts most. The review tool turns the score into an expected loss in dollars by multiplying it by the amount of the payment, so a score of 0.30 has to mean 30%. Focal loss gives up that property by design. With gamma 2, payments scored between 0.2 and 0.4 were fraud only 11% of the time. Isotonic regression on a separate week repaired the averages, but calibration then drifted faster than the control's over the eight weeks.

### Why it did not help

Diego's reading, which the rest of us share: the hard examples in our data are frequently hard because their label is wrong. A chargeback that arrives late looks like a legitimate payment with a high score. Focal loss tells the model to concentrate on precisely those. We checked the 500 legitimate payments with the largest weight under gamma 2, and 83 of them (17%) turned out to be fraud reported after the labels had been frozen.

## Decision

Rejected on September 18, 2025. Gannet continues with log loss. The custom objective stays in the repository behind a flag for six months and is then deleted.

## Limits

- We tested only the version with no class weight (alpha fixed at 0.5). Tuning alpha as well would have meant twelve arms, and with Bonferroni we would have needed a larger sample to see anything.
- Labels were frozen 45 days after the last payment. A longer wait would reduce label noise and might be kinder to focal loss.
- All customers were pooled. The two largest contribute more than half of the fraud cases, and we did not test each one alone.

## Follow-ups

1. Attack the imbalance through the data: undersample legitimate payments, with a correction of the probabilities afterward. Owner: Teodor. Not before the first quarter of 2026, because the training pipeline has to change first.
2. Repair late labels before the next retraining, starting with the 83 found here. Owner: Diego.
3. Write down what the review tool assumes about scores, since two people on the project did not know it. Owner: Teodor, done September 26, 2025.
