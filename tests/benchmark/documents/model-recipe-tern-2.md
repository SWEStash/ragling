# Training recipe: Tern-2

For version 2.3, trained in March and April 2026 on ShelfSeries v8. Maintained by the forecasting team. Questions to Lucia Ferrer.

## Network

A temporal fusion transformer with 21 M parameters. The hidden size is 384, with 8 attention heads, 2 recurrent layers in the encoder and 2 in the decoder. One encoder feeds two output heads, daily and weekly. Every head returns three quantiles: 0.1, 0.5 and 0.9.

## Loss

The loss is the quantile (pinball) loss, averaged over the three quantiles and over the horizon, then combined over the heads: 0.6 for daily and 0.4 for weekly. Each series is divided by its own mean over the encoder window plus one, so large stores do not dominate. The division is undone before computing any error that people will read.

Weeks marked as out of stock are masked in the loss. They remain visible to the encoder, together with the flag.

## Optimization

| Setting | Value |
|---|---|
| Optimizer | AdamW, betas 0.9 and 0.99 |
| Peak learning rate | 6e-4 |
| Warm-up | 2,000 steps, linear |
| Schedule | cosine down to 6e-6 |
| Batch size | 1,024 windows, all GPUs together |
| Step limit | 60,000 |
| Weight decay | 1e-3 |
| Dropout | 0.15 |
| Gradient clipping | norm 0.5 |
| Weight averaging | exponential moving average, 0.999 |

We count in steps, not epochs. A "window" is a random cut from a series, so there is no natural end of an epoch. The averaged weights are the ones that get evaluated and released. The raw weights are kept for one week and then deleted.

The clipping value is strict for a reason. A few series contain a single huge sale, and with a norm of 1.0 one such batch could undo hundreds of steps.

## Sampling of windows

Series are drawn in proportion to the square root of their sales volume. A tenth of each batch is forced to be cold start: the encoder window is cut to between 0 and 55 days, although more history exists. This is how the network learns to use the static inputs. Windows that contain a promotion in the decoder part are drawn twice as often as others.

## Validation

Three rolling folds of 28 days each, placed one after the other right before the test period. The score is the mean over the folds of the validation loss with the same head weights as in training. No random split is ever used. A random split leaks next week's promotion into this week's training, and it makes everything look about three points better than it is.

## Early stopping

Evaluation happens every 2,500 steps. Training ends when the mean fold score has not improved for 6 evaluations in a row. Nothing is stopped in the first 15,000 steps, since the daily head starts slowly. The runs for 2.3 stopped between 41,000 and 50,000 steps.

## Seeds and final fit

There are five seeds: 3, 17, 29, 42 and 58. The seed with the median score sets the number of steps, and then one last run with that seed is trained on all data up to the test period for the same number of steps, without early stopping. That last run is the release. We do not average the five networks. An ensemble gained 0.3 points of weekly WAPE in our check and would have multiplied the serving work by five.

## Hardware

Training takes 8 GPUs on Granite. One seed takes about 6 hours, so the five seeds use 240 GPU hours, and the final fit adds 56 because it covers more data. The total for a release is 296 GPU hours. Building the windows takes a further 3 hours on CPU and is reused between seeds.

The job saves its state every 2,500 steps and can continue after a restart. The random state of the sampler is saved as well. Before that was added, a restarted job saw the first windows twice.

## Tips from people who ran it

- Look at the two head losses separately. A falling total can hide a weekly head that is getting worse.
- If the P10 and P90 curves cross for more than 0.5% of points, the learning rate is too high. Crossed values are sorted at prediction time, but they are a sign of trouble.
- A hidden size of 512 needs a lower learning rate and brings nothing on slow movers.
- Do not raise the cold-start share above one in ten without checking fast movers. They pay for it.
- Mixed precision works with bf16. With fp16 the attention scores overflow on series with long runs of zeros.

## What has to be recorded

Record the commit, the seeds, the step count chosen by the median seed, the fold dates, and the validation score of each fold. If one fold is much worse than the other two, name the reason, which so far has always been a holiday. A release without fold dates gets sent back.
