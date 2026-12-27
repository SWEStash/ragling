# EXP-366: Resampling for class imbalance in Gannet

| | |
|---|---|
| Owner | Teodor Vance |
| Reviewers | Diego Arriaga, Hana Whitcombe |
| Dates | March 9 to April 10, 2026 |
| Report | April 17, 2026 |
| Outcome | Adopted |

## Question

Changing the loss function did not help Gannet last year. This time we leave the loss alone and change what the trees get to see. Most legitimate payments are redundant. If we drop most of them, each tree spends its splits closer to the boundary, and training is cheaper.

**Hypothesis.** Undersampling legitimate payments in training raises recall by at least 1.0 point at a false positive rate of 0.5%, once scores have been corrected back to the original fraud rate.

## Setup

Four arms, all with log loss, 950 trees and the same features:

- **No resampling** (control): about 1 fraud to 400 legitimate payments
- **1:50** undersampling
- **1:20** undersampling
- **SMOTE to 1:50**: synthetic frauds added by interpolation, no legitimate payments dropped

Five seeds per arm, as the current standard asks. For the undersampled arms each seed also draws a different subset, so the intervals include that source of variation. Graph features were computed on the *full* payment graph before sampling. We insist on this because our first attempt computed them after sampling, and accounts lost most of their neighbors.

Evaluation sample: 3,000,000 payments from ten weeks after the training period, 7,500 of them confirmed frauds (0.25%). It is a new sample, so recall here cannot be compared with that of earlier experiments. The threshold of each arm yields a false positive rate of 0.5%, or 14,963 false positives.

## Results

| Arm | Frauds caught | Recall at 0.5% FPR | Difference (points) | 95% CI | Precision | Training time |
|---|---|---|---|---|---|---|
| No resampling | 4,875 | 65.0% | | | 24.6% | 100% |
| Undersampling 1:50 | 5,063 | 67.5% | +2.5 | +1.6 to +3.4 | 25.3% | 42% |
| Undersampling 1:20 | 4,980 | 66.4% | +1.4 | +0.5 to +2.3 | 25.0% | 31% |
| SMOTE to 1:50 | 4,838 | 64.5% | -0.5 | -1.4 to +0.4 | 24.4% | 137% |

Three comparisons against one control; Holm's procedure leaves both undersampling arms significant. The direct comparison of 1:50 with 1:20 gives +1.1 points (CI +0.3 to +1.9), so the milder ratio is really better and not just nominally so.

SMOTE was a waste of time, literally. Interpolating between two frauds gives a payment with half a merchant category and an amount nobody would try, and the graph features of a synthetic account are meaningless.

### Correcting the scores

A model trained on 1:50 believes that fraud is about eight times as common as it is. We correct each score with the usual formula, p = b*s / (b*s - s + 1), where b is the fraction of legitimate payments kept in training, here 0.125. After the correction, payments scored between 0.2 and 0.4 were fraud 29% of the time, against 30% for the control. No isotonic regression was needed.

The correction does not change the ranking of payments, and therefore not recall either. Skipping it would not show in any table above, yet the review tool would then overstate expected losses several times over.

## Decision

Adopted on April 16, 2026: legitimate payments are undersampled to 1:50 for training, and the correction is applied inside the scoring function, not in the clients. Diego made the second part a condition. The fraction b is stored with the model, and a release with no stored fraction must fail its checks.

## Limits and loose ends

- The gain is not uniform. For payments under $20 recall did not improve (+0.2 points, CI -1.5 to +1.9). Most of it comes from payments between $100 and $1,000.
- Dropping legitimate payments at random treats all customers alike, so the smallest customer was left with 38,000 legitimate payments in training. Its own interval is too wide to conclude anything.
- We did not combine undersampling with focal loss. Nobody volunteered.

## Follow-ups

1. Stratify the undersampling by customer, with a floor of 100,000 legitimate payments each. Owner: Teodor, June 2026.
2. Spend part of the saved training time on more frequent retraining, and measure whether it is worth it. Owner: Hana.
3. Delete the focal loss objective from the repository; its six months have passed. Owner: Teodor, done April 20, 2026.
