# EXP-342: Longer learning-rate warmup for Plover-7B

**Owner:** Rafe Lindqvist. **Reviewers:** Marcus Oller, Mei Castellanos
**Ran:** October 6 to October 24, 2025. **Report date:** October 31, 2025
**Status:** closed, change rejected

## Background

A longer warmup had paid off on one of our encoders in the spring, and since then it has come up in every planning meeting for the language models. The argument for it is easy to make: Plover-7B is larger, its training data is noisier, and nobody enjoys an unstable start. The argument against it is that we train LoRA adapters on short schedules. The adapter's output matrix starts at zero, so the first updates are small whatever the schedule does, and every step spent warming up is a step not spent learning.

We ran it to stop arguing.

## Hypothesis

Raising the linear warmup from 100 steps to 300 or 1,000 steps improves answer accuracy by at least 1.0 point on the experiment's question set.

## Setup

- LoRA rank 16, alpha 32, dropout 0.05, in all arms of this experiment
- AdamW, peak learning rate 2e-4, linear warmup followed by linear decay to zero
- 2,400 total steps, 64 question-document pairs per step
- Three arms: 100 steps (control), 300 steps, 1,000 steps
- 3 seeds per arm, nine runs in all
- Evaluation: 2,400 questions held out for this experiment, with answers graded as correct or incorrect by an LLM judge. Two annotators regraded a random 240 of them and agreed with the judge on 91%.

The question set was put together for this comparison and is somewhat harder than what we normally track: 40% of the questions need facts from two passages. Treat every figure as a difference within this set.

## Results

| Arm | Answer accuracy vs. control (points) | 95% CI | Final training loss vs. control |
|---|---|---|---|
| 300 steps | -0.2 | -1.2 to +0.8 | +0.01 |
| 1,000 steps | -1.4 | -2.5 to -0.3 | +0.06 |

The intervals come from a bootstrap over questions, paired by question, on accuracy averaged over seeds. With a Bonferroni correction for two comparisons, the loss of accuracy in the 1,000-step arm is still significant (p = 0.012 against a threshold of 0.025).

No run in any arm diverged, spiked or collapsed. Gradient norms stayed below the clipping threshold of 1.0 on more than 99% of steps, control included. In short, there was no instability for a longer warmup to cure.

The 1,000-step arm looks undertrained. It spends 42% of its steps below the peak rate on the way up, and its validation loss was still falling when training ended. That suggested an obvious objection, so we ran one more arm after the fact: 1,000 warmup steps with total steps extended to 3,300, which gives the same 2,300 decay steps as the control. The difference in accuracy shrank to -0.3 points (CI -1.4 to +0.8). It costs 38% more GPU time to end up where we started. This arm was not in the plan and we report it as exploratory.

### Where the errors were

Rafe read 150 answers that the control got right and the 1,000-step arm got wrong. Around half were answers that quoted a correct passage and then drew the wrong conclusion; about a fifth ignored the instruction to answer from the passages only. Those are habits the adapter picks up late in training, which fits with the undertraining story.

## Decision

Rejected on October 30, 2025. Plover-7B keeps a linear warmup of 100 steps. The 300-step arm is harmless, but harmless was not the hypothesis.

Marcus added one line to the decision: the outcome is specific to adapters on schedules of a few thousand steps, and it neither contradicts nor weakens the encoder result.

## Limits

The experiment says nothing about the 13 B sibling. Its adapters use the same recipe, but it was not run. It also says nothing about peak rates above 2e-4. We had planned an arm at 4e-4, where warmup might matter more, and dropped it when the cluster queue got long.

One seed of the control was trained twice because the first attempt used last month's tokenizer files by mistake. The discarded run is kept in the tracker, tagged `invalid`, so that nobody counts it as a tenth run.

## Follow-ups

1. Test the peak rate itself (1e-4, 2e-4, 4e-4) before touching the schedule again. Owner: Rafe, planned for the first quarter of 2026.
2. Early stopping on answer accuracy and not on validation loss, since the two disagreed on the best checkpoint in four of the nine runs. Owner: Mei.
3. Close the "copy the encoder warmup" ticket and link this report.
