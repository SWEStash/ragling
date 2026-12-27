# Training recipe: Heron family

Applies to Heron-S 3.2 and Heron-L 2.4. Last edited November 14, 2025, by Marcus Oller's team. Both models use TicketBank v4. Read this together with the distillation note, which explains the loss used for the small model.

## Order of work

1. Continue masked-language pretraining on raw ticket text (Heron-L only).
2. Fine-tune Heron-L on the 42 labels.
3. Train Heron-S with a Heron-L teacher.
4. Fit the calibration temperature on validation data, one value per model.

Step 1 is expensive and is not repeated for every release. The checkpoint in use was made in September 2025. It masked 15% of the tokens and ran for 90,000 steps with a learning rate of 5e-5.

## Settings side by side

| Setting | Heron-S 3.2 | Heron-L 2.4 |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Betas | 0.9, 0.999 | 0.9, 0.98 |
| Peak learning rate | 4e-5 | 1.5e-5 |
| Warm-up | 3% of steps | 6% of steps |
| Decay after warm-up | linear to zero | cosine to 1e-7 |
| Layer-wise decay factor | none | 0.88 |
| Global batch size | 512 | 128 |
| Maximum epochs | 8 | 5 |
| Weight decay | 0.02 | 0.01 |
| Dropout | 0.05 | 0.10 |
| Label smoothing | none | 0.05 |
| Gradient clipping, norm | 1.0 | 1.0 |
| Precision | fp16 | bf16 |
| Seeds | 11, 23, 47, 71, 89 | 11, 23, 47 |

Warm-up is given as a share of training. The fixed step counts from EXP-311 belong to its shorter 18,000-step schedule.

Weight decay is not applied to biases and layer normalization. The layer-wise factor means that each layer of Heron-L learns at 0.88 times the rate of the layer above it, so the lowest layers barely move. Without it, the pretrained knowledge of ticket language washes out during the second epoch.

## Sampling

Label counts are very uneven. We draw tickets with a weight of one over the square root of the label count, capped at 8 times the weight of the most common label. Full balancing was dropped long ago: it made the model predict rare labels everywhere. The sampler is reset at every epoch with the run seed.

Tickets from the same conversation never cross between training and validation. The grouping key is `thread_id`. If the key is missing the job stops, on purpose.

## Early stopping

The measure is macro F1 on validation. Heron-L is evaluated every 4,000 steps with a patience of 3 evaluations. Heron-S is evaluated every 1,500 steps with a patience of 4. An improvement under 0.0005 does not count. For the releases above, Heron-L stopped during epoch 4 and Heron-S ran through all 8 epochs, which suggests that there was a little left to gain.

After stopping we go back to the best checkpoint, not the last one.

## Choosing the released seed

Every seed is trained to the end. We release the seed with the median validation score, not the best. With three to five runs the best one is mostly lucky, and its advantage does not survive on the test set. The spread is written in the run summary. If the standard deviation of macro F1 is above 0.004, someone has to explain it before release.

## Hardware and time

| Run | GPUs | Hours per seed | Seeds | GPU hours |
|---|---|---|---|---|
| Heron-L pretraining, step 1 | 16 | 61 | 1 | 976 |
| Heron-L fine-tuning | 4 | 34 | 3 | 408 |
| Heron-S student training | 4 | 5 | 5 | 100 |

All three run on Basalt. Teacher scoring is not in this table. With 32 tickets per GPU, Heron-L reaches its batch of 128 on four GPUs without gradient accumulation. On fewer GPUs, use accumulation to keep 128. Do not shrink the batch and keep the learning rate, as that is how two people lost a week.

## Things that went wrong while tuning

- With fp16, Heron-L produced NaN losses after about 9,000 steps. That is why it uses bf16. Heron-S has never had the problem.
- A learning rate above 2.5e-5 makes Heron-L diverge on some seeds and not on others. A single good run at 3e-5 proves nothing.
- Freezing the embeddings saves memory but costs almost a point on Spanish tickets.
- Shuffling once per job instead of once per epoch made the validation curve look like a staircase.

## Reproducibility

The seed controls weight initialization of the head, dropout, and the order of the data. Two runs with the same seed on the same number of GPUs differ by less than 0.0008 in macro F1. They are not bit-identical, because some GPU kernels are not deterministic and forcing them costs around 20% in speed. Changing the number of GPUs changes the data order, and with it the result.

## Before registering a model

- Run the evaluation from the registered bundle and not from the training checkpoint.
- Confirm that the temperature was fitted on validation data only.
- Attach the seed list and the reason for any seed that was dropped. "It looked bad" is not a reason. A crashed node is one.
- Record the start checkpoint of step 1 by its hash, not its name.
