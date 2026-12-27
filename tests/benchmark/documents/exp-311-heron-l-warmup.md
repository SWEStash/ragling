# EXP-311: Longer learning-rate warmup for Heron-L

**Owner:** Mei Castellanos. **Reviewers:** Marcus Oller, Owen Tarrant
**Ran:** March 3 to March 21, 2025. **Report date:** March 28, 2025
**Status:** closed, change adopted

## Why we ran this

Two of our last seven fine-tuning runs of Heron-L had to be thrown away. In both, the training loss climbed between steps 600 and 1,100, the gradient norm sat at the clipping threshold for hundreds of steps, and the encoder ended up predicting the four most frequent labels for nearly everything. Restarting with another seed fixed it each time, which is not a fix we like to depend on. Heron-S, trained with the same schedule, has never done this.

The schedule in question warms up linearly over 500 steps and then follows a cosine decay. It was chosen for the smaller model and copied across.

## Hypothesis

Raising the linear warmup from 500 to 2,000 steps will (a) improve macro F1 by at least 0.5 points on our evaluation sample and (b) remove the collapsed runs. We wrote down 0.5 points as the smallest change that would justify touching the recipe.

## Setup

| Item | Value |
|---|---|
| Optimizer | AdamW, weight decay 0.01 |
| Peak learning rate | 3e-5 |
| Total steps | 18,000 |
| Batch size | 256 tickets |
| Gradient clipping | 1.0 |
| Warmup arms | 500 (control), 1,000, 2,000, 4,000 steps |
| Seeds per arm | 3 for the quality comparison |
| Evaluation sample | 24,000 tickets, drawn for this experiment only |

Total steps stayed fixed, so a longer warmup means a shorter decay. Data order was shared between arms for a given seed. Nothing else changed.

Three seeds are too few to say anything about collapses, so we added a separate stability check: 20 short runs of 3,000 steps for the control and 20 for the 2,000-step arm. A run counted as collapsed when its validation loss at step 3,000 was above its value at step 500.

The evaluation sample is not the one behind any published figure for the model. We only report differences against the control, and they should not be added to or subtracted from other numbers.

## Results

Confidence intervals are 95%, from a paired bootstrap over tickets with 10,000 resamples, averaged across seeds. The three comparisons with the control were Bonferroni-corrected for the significance call; the intervals below are not corrected.

| Warmup steps | Macro F1 vs. control (points) | 95% CI | Significant after correction |
|---|---|---|---|
| 1,000 | +0.4 | -0.1 to +0.9 | no |
| 2,000 | +0.9 | +0.5 to +1.3 | yes |
| 4,000 | +0.7 | +0.2 to +1.2 | yes |

In the stability check, 4 of the 20 control runs collapsed and none of the 20 runs with the longer warmup did. Fisher's exact test gives p = 0.11, so on its own that count proves little. Together with the gradient traces it was enough to convince the reviewers: with 500 steps the gradient norm hit the clipping threshold on 31% of steps before step 1,500, against 6% with 2,000.

Micro F1 barely moved (+0.2 points, CI -0.1 to +0.5). The gain sits in the less frequent labels, which is where a head that has been knocked about early in training would be expected to suffer.

The 4,000-step arm is slightly worse than the 2,000-step arm, but the interval for the difference between the two includes zero. We do not read anything into the ordering.

## Decision

Adopted on March 27, 2025. Fine-tuning runs of Heron-L use a linear warmup of 2,000 steps, with the peak rate and the number of total steps left as they are. The choice of 2,000 over 4,000 was made on cost of iteration: when a run is going to fail, we would like to see it before a quarter of the budget has gone.

Heron-S keeps 500 steps. We did not test it here and nobody has seen it misbehave.

## Things to keep in mind

- The result belongs to full fine-tuning of an encoder at a peak rate of 3e-5. Mei tried one run at 5e-5 out of curiosity; it collapsed even with the long warmup. That is a single run.
- Warmup is expressed in steps, not as a share of training. Somebody who halves the total steps should revisit it, because at 9,000 steps the warmup would take up 22% of the run.
- One seed of the 4,000-step arm was interrupted by a node drain and resumed from a checkpoint at step 7,500. We compared its loss curve with the other two and kept it.

## Follow-ups

1. Try layer-wise learning-rate decay, which addresses the same symptom from another direction. Assigned to Mei, no date.
2. Add an automatic stop when the gradient norm stays at the clipping threshold for 200 consecutive steps. Assigned to Joaquin Merritt, due April 30, 2025.
3. Check whether the same reasoning carries over to the language models. Marcus is skeptical, since adapters start from a zero update and there is less to protect. He asked for a separate experiment and not an extrapolation from this one.
