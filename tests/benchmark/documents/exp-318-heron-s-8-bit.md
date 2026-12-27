# EXP-318: 8-bit quantization of Heron-S

Joaquin Merritt, with Callum Reyes. Experiment dates April 14 to May 9, 2025. Written up May 16, 2025.

## Summary

Static 8-bit quantization cuts p95 latency of Heron-S by 41% on the CPU machines we tested and costs 0.3 points of macro F1, inside the margin we had agreed on beforehand. Adopted, with the classification head left in 32-bit floating point.

## Hypothesis

An 8-bit version of the model is *not worse* than the 32-bit version by more than 0.5 points of macro F1, and it is at least 25% faster at p95. This is a non-inferiority test. We accept a small loss on purpose; what we have to show is that the loss is smaller than the margin.

Why 0.5 points: it is about half of the difference we see between two consecutive monthly retrainings on the same evaluation sample. Below that, customers have never noticed.

## Setup

Three variants of one trained checkpoint. No training was repeated, so there are no seeds to speak of.

1. **Float32**, the reference.
2. **Dynamic int8**: linear layers stored in 8 bits, activation ranges computed at run time.
3. **Static int8**: activation ranges fixed in advance from a calibration pass over 5,000 tickets, per-channel weights, classification head excluded.

We measured quality on 30,000 tickets sampled for this experiment, which do not overlap with the calibration tickets. We measured latency on a single 8-core machine with 4 threads, batch size 1, inputs of up to 256 tokens, 50,000 requests per variant after a warm-up of 2,000. Machines in production differ, so the ratios matter and the absolute milliseconds do not; we left the latter out.

## Results

| Variant | Macro F1 vs. float32 (points) | 95% CI | p95 latency vs. float32 | Memory vs. float32 |
|---|---|---|---|---|
| Dynamic int8 | -0.1 | -0.3 to +0.1 | -29% | -68% |
| Static int8 | -0.3 | -0.45 to -0.15 | -41% | -71% |

Both variants pass: the lower end of each interval is above -0.5. Static int8 is measurably worse than the reference, though not by an amount we care about.

The average hides some unevenness. Two rare labels, with fewer than 60 examples each in the sample, lost 2.1 and 2.6 points under static quantization. With so few examples the intervals are wide and both include zero. We looked at the individual tickets and did not find a pattern.

### What went wrong first

The first static variant quantized everything, including the classification head, and lost 1.7 points of macro F1 (CI -2.0 to -1.4). The head's activations have a long tail, and a single range for all of them pushed small logits together. Leaving the head in float32 recovered 1.4 of those points and added less than 1 MB. We should have started there.

Calibration size matters less than we feared. Calibrating with 1,000, 5,000 and 20,000 tickets gave macro F1 within 0.1 points of each other. The mix matters more: calibrating only with short tickets cost another 0.6 points, because long inputs then fell outside the recorded ranges.

## Decision

Adopted on May 15, 2025. Heron-S is served as static int8 with the head excluded. Dynamic int8 stays as the fallback for machines without the vector instructions that static kernels need, where static ran *slower* than the reference by 12%.

Conditions attached by Callum:

- Every new checkpoint is calibrated again. Ranges are not carried over from one version to the next.
- The non-inferiority test is repeated for each release, with the same margin of 0.5 points.
- The float32 checkpoint is always kept, because it is the one that gets fine-tuned.

Heron-L was not part of this. It runs on GPU, where 8-bit weights save memory it does not lack, and nobody has asked for it.

## Follow-ups

- Joaquin: publish the calibration script with a check that the length distribution of the calibration sample matches recent traffic. Due June 6, 2025.
- Callum: decide which machine types get the fallback. Due June 13, 2025.
- Not planned: 4-bit weights for this model. At 66 M parameters the float32 weights are only about 264 MB, so going below 8 bits would save tens of megabytes and add risk.

## Appendix: agreement between variants

A different way to look at the same data. Of the 30,000 tickets, static int8 and float32 gave the same top label to 29,238 (97.5%). In the 762 disagreements, the reference was right 301 times, the quantized model was right 214 times, and both were wrong 247 times.
