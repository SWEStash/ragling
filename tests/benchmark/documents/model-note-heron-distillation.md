# How Heron-S is distilled from Heron-L

Note by Marcus Oller and the language models team, August 21, 2025. It describes the training of Heron-S 3.2. The first Heron-S versions, before 3.0, learned from human labels only.

## Why distill at all

Heron-S has 66 M parameters and Heron-L has 304 M. Trained on the labels alone, the small model learns that a ticket is a Late delivery and nothing more. The large model says that it is a Late delivery with 0.7 and a Missed pickup with 0.2. That second number is the useful part, since most mistakes happen between neighboring labels. Distillation passes it on.

## Teacher

The teacher is Heron-L 2.3, the version in service during the summer of 2025. We use the average of the logits from its three training seeds and not only the released one. The average is smoother, and it costs nothing at serving time because only the student is served.

The teacher is frozen. It runs without dropout and without its calibration temperature: the raw logits are stored, and any softening is part of the loss.

## Student

The student has 6 layers with a hidden size of 768. The teacher has 24 layers with a hidden size of 1,024. Because the sizes differ, layers cannot be copied from the teacher. The student starts from the weights of Heron-S 3.1.

## What the two models read

The student reads at most 256 tokens. The teacher could read more, but during scoring it is given exactly the shortened text that the student will see. We tried the full text first. The student was then asked to reproduce certainty about words it could not see, and it became overconfident on long tickets.

## Training material

There are two sources:

- the labeled tickets of the training split, with human label and teacher logits;
- 2.2 M unlabeled tickets, with teacher logits only.

Unlabeled tickets are filtered before use. If the highest softened probability of the teacher is under 0.35 the ticket is dropped, since the teacher has nothing to teach there. The filter removes about 6% of them. Each batch has one unlabeled ticket for every labeled one.

## Loss

| Part | Weight | Applies to |
|---|---|---|
| Soft targets: KL divergence, distillation temperature 3 | 0.7 | all tickets |
| Hard labels: cross-entropy | 0.2 | labeled tickets |
| Hidden states: mean squared error | 0.1 | all tickets |

The soft part is multiplied by the square of the temperature, which is 9, to keep its gradients at the same scale as the rest. For unlabeled tickets the hard part is simply absent, and the other weights are not raised to compensate.

The hidden-state part compares student layers 2, 4 and 6 with teacher layers 8, 16 and 24. A linear projection from 768 to 1,024 sits between them. It is thrown away after training. This part is switched off for the last two epochs, so the student can settle on the labels.

The distillation temperature of 3 is not the calibration temperature in the model card. They have nothing to do with each other, and people mix them up in almost every review.

## Order of the work

1. Score all tickets with the three teacher seeds. This takes 58 GPU hours. Logits are stored as 16-bit floats, keyed by ticket.
2. Train the student with the settings of the Heron family recipe.
3. Fit the calibration temperature of the student on validation data.
4. Compare the student with the teacher.

Step 1 has to be repeated if the teacher, the truncation or the label list changes. A stale file of logits is hard to spot. The loss still falls, just to a slightly higher value. The training job therefore checks a hash made of these three things and refuses to start if it does not match.

## Acceptance

| Check | Limit | Heron-S 3.2 |
|---|---|---|
| Same top label as the teacher | at least 0.93 | 0.944 |
| Loss of macro F1 against the teacher | at most 0.050 | 0.036 |
| Worst single label, loss of F1 | at most 0.12 | 0.097 |
| Tickets where the student is right and the teacher wrong | reported only | 2.1% |

The worst label in 3.2 is Customs hold. Its tickets are long, and the deciding words are often in the part that was cut.

The macro F1 comparison uses validation data and the teacher with the shortened text. It is therefore not the difference between the two model cards, which are based on other versions and other input lengths.

## What the student inherits

Mistakes, too. Where the teacher is confidently wrong, the student learns the same error, and a correct human label with a weight of 0.2 is not enough to stop it. Before scoring we correct the known problems: 14 regular expressions identify carrier templates that the teacher gets wrong, and for these tickets the soft part is turned off.

Bias is inherited in the same way. The fairness check is run on the student separately, never assumed from the teacher.

## Open questions

- Is a second student size worth it, between the two? Nobody has asked for one with a real use case.
- Would a mix of teachers help on Spanish? The current three seeds agree with each other too often to add much there.
- Can the unlabeled set be smaller? The last 0.7 M tickets seemed to bring little, but this was seen on one seed only.
