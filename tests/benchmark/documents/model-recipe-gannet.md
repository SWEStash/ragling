# Training recipe: Gannet

This page describes how Gannet 5.1 is trained. Data: LedgerGraph v11. Date: June 18, 2026. Maintainer: Diego Arriaga's fraud team.

The sampling and calibration below are those of 5.1, which was already in validation when EXP-366 was decided. The sampling and correction adopted there apply from the next version on.

## Shape of the pipeline

Two stages run one after the other. The graph stage learns a vector for each account and computes counts over its neighborhood. The tree stage takes these features and the payment fields and produces a raw score. A last step maps the raw score to a probability and then to the scale from 0 to 1000.

The stages are trained on different time periods. If the trees saw vectors learned from the same payments, they would trust them too much, and live results would be far below validation.

## Time periods

| Period | Length | Use |
|---|---|---|
| A | 6 months | training the graph stage |
| B | 9 months | training the trees |
| C | 1 month | early stopping |
| D | 1 month | calibration |

A gap of 14 days separates each period from the next. Payments from the most recent 60 days are not used at all, because their labels are not final yet.

## Graph stage

A two-layer GraphSAGE network with mean aggregation, 25 neighbors sampled in the first hop and 10 in the second. The vector has 64 dimensions. The training task is to predict whether two accounts will share a device within the next 30 days, so no fraud labels are involved. Optimizer Adam, learning rate 0.003, batch of 4,096 links, 10 epochs, no early stopping, seed 7.

Besides the vector, 38 plain features are computed, such as the number of cards per device and the share of known fraud within two hops. The plain ones carry most of the weight in the trees. The vector helps mainly on accounts with few direct links.

## Tree stage

XGBoost with the histogram method.

| Parameter | Value |
|---|---|
| `objective` | binary:logistic |
| `learning_rate` | 0.04 |
| `max_depth` | 7 |
| `min_child_weight` | 40 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.6 |
| `reg_lambda` | 4 |
| `reg_alpha` | 0.5 |
| `scale_pos_weight` | 12 |
| `max_bin` | 256 |
| Round limit | 2,000 |

All fraud cases are kept. Honest payments are sampled down to 60 for each fraud case, with sampling done per merchant so that small merchants do not vanish. The sampling and the positive weight both push raw scores up, so they are far too high. They must never be read as probabilities before calibration.

Monotonic constraints are set on three features: number of previous disputes, number of cards on the device and share of fraud within two hops. More of any of them can only raise the score. Without the constraints, some reasons shown to analysts pointed the wrong way.

## Early stopping

The measure is PR AUC on period C. Training stops after 60 rounds without improvement. For 5.1 the best round was 950, and that is the number of trees in the release. Do not use ROC AUC here: it hardly moves after round 300, and the model would stop far too soon.

## Calibration

Isotonic regression on period D, with the full stream of payments and not the reduced sample. The probability p becomes a score through a fixed curve on the log-odds, so that the cut-offs keep a similar meaning between versions. The curve is part of the bundle.

## Seeds

The trees are trained with seeds 7, 19, 37, 61 and 83. The release uses seed 7, always. The others only measure stability: the standard deviation of PR AUC on period C must stay at or below 0.004. For 5.1 it was 0.0026. If a run fails the check, the usual cause is `min_child_weight` being too low for a small channel.

## Hardware

- Graph stage: 2 GPUs on Basalt for 8.5 hours, or 17 GPU hours.
- Tree stage: one machine with 64 CPU cores, 2.2 hours per seed, 11 hours in total.
- Feature computation: about 5 hours on the same machine. It needs 400 GB of memory, and that is the real limit when scheduling.

Trees can be trained on a GPU as well, and are faster there. The results differ slightly from the CPU ones, and since live scoring runs on CPU we prefer to stay with it.

## Mistakes to avoid

- Computing neighborhood fraud shares with labels that were not known at the time of the payment. Every such feature has an `as_of` time, and a test checks 10,000 random rows.
- Tuning on period D. It is used once.
- Filling missing graph features with zero. Zero means "no neighbors", and missing means "unknown". Leave them missing, as XGBoost handles that.
- Dropping duplicates by amount and time. Two identical payments a second apart are often fraud, and that is precisely the signal.
- Changing the sampling ratio without fitting the calibration again.
