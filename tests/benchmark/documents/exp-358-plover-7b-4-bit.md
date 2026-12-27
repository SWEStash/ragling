# EXP-358: 4-bit quantization of Plover-7B

Joaquin Merritt, with Rafe Lindqvist. Experiment dates February 2 to February 27, 2026. Written up March 6, 2026.

## Summary

We hoped to fit Plover-7B into a quarter of its memory without anybody noticing. Memory did fall by about 70%. Answer accuracy fell too, by 2.6 points with the better-known method and 1.7 points with the other, and both miss the margin of 1.0 point. Rejected for customer traffic. Allowed on development machines.

## Hypothesis

A 4-bit version is not worse than the 16-bit version by more than 1.0 point of answer accuracy (non-inferiority), while memory for the weights falls by at least 60%.

## Setup

We compared one merged checkpoint in three forms:

- **bf16**, the reference: about 14 GB of weights
- **NF4**, quantized on load, double quantization on, bf16 compute
- **Calibrated 4-bit**, a post-training method that adjusts weights group by group (group size 128) using 512 calibration prompts

The evaluation set had 2,000 questions with their retrieved passages frozen, so all variants read exactly the same text. An LLM judge graded each answer three times and the majority grade counted. Decoding was greedy. Speed was measured on one GPU with 16 concurrent requests, prompts of 3,000 tokens on average, and answers capped at 400 tokens.

The question set belongs to this experiment. We give differences, not scores.

## Results

| Variant | Answer accuracy vs. bf16 (points) | 95% CI | Citations that support the answer (points) | Weight memory | Throughput vs. bf16 |
|---|---|---|---|---|---|
| NF4 | -2.6 | -3.9 to -1.3 | -3.1 | 4.1 GB | -18% |
| Calibrated 4-bit | -1.7 | -2.9 to -0.5 | -1.2 | 4.2 GB | +9% |

Neither lower bound is anywhere near -1.0. The estimates themselves are already past the margin, so more questions would not rescue the hypothesis.

NF4 was also slower, which surprised some of us and should not have. It unpacks weights on the fly and is meant for training adapters in little memory. It was never designed as a serving format.

### Which questions suffer

| Question type | Share of set | NF4 vs. bf16 (points) | Calibrated vs. bf16 (points) |
|---|---|---|---|
| Single fact | 55% | -0.7 | -0.4 |
| Numbers and units | 20% | -6.8 | -4.5 |
| Two or more passages | 25% | -3.4 | -2.3 |

Numbers are the problem. The typical failure is a digit swapped or a unit dropped when the model copies a value out of a table: "1,450 kg" comes back as "1,540 kg". For a product whose users ask about freight limits and invoice amounts, that is the worst place to lose accuracy, and it weighed more in the discussion than the average did.

We tried leaving the last four layers and the output head unquantized in the calibrated variant. The loss shrank to 1.2 points (CI -2.3 to -0.1), at 5.7 GB. Better, still outside the margin. This was an extra arm, decided after seeing the first results.

## Decision

Rejected for serving on March 5, 2026. Customer traffic stays on bf16. Marcus Oller approved the calibrated 4-bit files for notebooks and laptops, on the condition that nobody reports quality figures obtained with them.

An 8-bit variant was discussed. The case for it is weak today: at 16 concurrent requests the memory pressure comes from the key-value cache and not from the weights, and the cache is not touched by weight quantization. Callum Reyes will reopen the question if we ever have to share a GPU between two models.

The success of 8-bit weights in our ticket classifier last year is not evidence for this case. That model picks one label out of a list; this one has to reproduce text digit by digit, and small errors add up along the answer.

## Follow-ups

1. Quantize the key-value cache to 8 bits and leave the weights alone. Owner: Joaquin, second quarter of 2026.
2. Add a "numbers and units" slice of at least 400 questions to every future test of a serving change. Owner: Rafe, done March 13, 2026.
3. Mark the 4-bit files as `dev-only` in their file names. Owner: Joaquin, done.

## Notes on method

No model was trained, so the seed requirement does not apply. Repeating the judge on the bf16 answers with another random order of questions changed the grade of 1.4% of them. That noise is the same for all variants and is included in the bootstrap. Two questions were removed because their passages had been cut in the middle of a table, leaving 1,998 in the calculation.
