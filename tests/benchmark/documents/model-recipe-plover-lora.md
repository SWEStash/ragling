# Training recipe: Plover LoRA fine-tuning

Covers Plover-7B 1.6 and Plover-13B 1.3. Last edited May 21, 2026. Language models team, Marcus Oller. Data for both: DocPairs v3.

## Idea

We start from a public open-weight model and never touch its weights. Small LoRA matrices are trained next to the attention layers. The training has two stages: supervised fine-tuning on question, passages and answer, then a short round of preference training that teaches the model to prefer the grounded answer over the fluent one.

The two sizes follow the same steps. The values are not the same, and copying them from one column to the other has gone badly in both directions.

## Stage 1: supervised fine-tuning

| Setting | Plover-7B 1.6 | Plover-13B 1.3 |
|---|---|---|
| `lora_r` | 32 | 48 |
| `lora_alpha` | 64 | 96 |
| `lora_dropout` | 0.05 | 0.08 |
| Target modules | query, key, value, output | query, value |
| Optimizer | AdamW | AdamW |
| Peak learning rate | 2e-4 | 1.2e-4 |
| Warm-up | 3% of steps | 5% of steps |
| Schedule | cosine to 10% of peak | cosine to zero |
| Batch per GPU | 4 | 2 |
| Gradient accumulation | 4 | 8 |
| GPUs | 8 | 8 |
| Effective batch | 128 | 128 |
| Epochs | 3 | 2 |
| Longest training sequence | 12,288 tokens | 24,576 tokens |
| Weight decay | 0.01 | 0 |

EXP-342 kept a 100-step warm-up for its short schedule of 2,400 steps. The full runs described here are longer and use a share of the steps.

The scale factor, alpha divided by rank, is 2 in both cases. The loss is computed on the answer tokens only. The passages and the question are masked. Both models train in bf16 without quantizing the base model. The 13 B one also needs gradient checkpointing to fit in memory.

Sequences shorter than the limit are grouped by length and not packed together. Packing let answers look at passages of the neighboring example in one of our earlier attempts, and we have avoided it since.

## Mixing in refusals

Without examples of refusal, a fine-tuned model answers everything. Each batch therefore contains a fixed share of questions whose passages lack the answer: 18% for Plover-7B and 22% for Plover-13B. The larger model needs more, since it knows more by itself and is more tempted to use it. Above 25%, wrong refusals went up quickly in both sizes.

Half of these refusal examples use passages that are close to the topic. Easy ones teach nothing.

## Stage 2: preference training

Direct preference optimization (DPO) on pairs of answers to the same question. The LoRA matrices of stage 1 keep training, no new ones are added.

| Setting | Plover-7B 1.6 | Plover-13B 1.3 |
|---|---|---|
| Beta | 0.10 | 0.15 |
| Learning rate | 5e-6, constant | 3e-6, constant |
| Epochs | 1 | 1 |
| Effective batch | 64 | 32 |

The rejected answers are sampled from the stage 1 model itself, and a person confirms that they contain something unsupported. If the answers get shorter by more than 15% during this stage, stop: the model has learned that saying less is safer.

## Early stopping

Stage 1 is evaluated every 500 steps on 400 validation questions with greedy decoding. The measure is groundedness, not the loss. The loss keeps falling while the model begins to copy whole passages. Patience is 3 evaluations. Stage 2 has no early stopping and always runs its single epoch.

## Seeds

Two seeds, 101 and 202. Large models are too costly for more. Both must pass the release checks, and the one with the higher groundedness is released. If they differ by more than 1.5 points in correctness, a third run with seed 303 is required. This happened once, with an early build of the 13 B model.

## Hardware

Everything runs on Granite.

| Model | Stage 1, both seeds | Stage 2, both seeds | Total GPU hours |
|---|---|---|---|
| Plover-7B 1.6 | 448 | 92 | 540 |
| Plover-13B 1.3 | 1,120 | 190 | 1,310 |

Evaluation by human graders takes four working days and is usually the slowest part of a release.

## After training

1. Merge the LoRA matrices into the base weights in full precision.
2. Compare the merged model with the unmerged one on 50 fixed prompts. The greedy output must be equal in at least 48. Small numerical differences explain the rest.
3. Fit the grounding classifier again on answers from the new model.
4. Register the merged weights, and keep the LoRA matrices as an attachment.

Step 3 is easy to forget, because nothing breaks. The classifier just becomes too strict or too generous.

## Lessons

- A rank of 64 for the 7 B model improved training loss and nothing else.
- Training on the feed-forward layers too made answers better written and less faithful.
- Shuffle the passages. If the correct one is always first in training, the model learns the position.
- Keep the prompt format fixed between training and use. One missing line break cost two points of groundedness.
