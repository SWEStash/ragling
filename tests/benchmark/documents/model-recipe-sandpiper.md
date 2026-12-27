# Training recipe: Sandpiper contrastive training

Version covered: Sandpiper 2.1, trained in January 2026 with DocPairs v3. Written by the language models team, edited February 19, 2026.

## Goal

Pull a query and its passage together, and push the query away from every other passage in the batch. The model is an encoder with 110 M parameters. The final vector is the mean of the token vectors, normalized to length 1, with 768 dimensions.

## Loss

InfoNCE with in-batch negatives, using cosine similarity divided by a temperature of 0.03. The temperature is fixed. We tried to learn it, and it drifted down until the training followed only the very hardest negatives, many of which were in fact correct passages.

The loss is computed in both directions, query to passage and passage to query, with weights of 0.8 and 0.2.

## Settings

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Peak learning rate | 5e-5 |
| Warm-up | 1,000 steps |
| Schedule | linear to zero |
| Global batch | 4,096 queries |
| Hard negatives per query | 4 |
| Epochs | up to 6 |
| Weight decay | 0.01 |
| Dropout | 0.1 |
| Gradient clipping | norm 1.0 |
| Longest query / passage | 64 / 512 tokens |
| Precision | bf16 |

A contrastive loss gets better with more negatives, so the batch is as large as we can afford. It does not fit in memory in one piece. Gradient caching computes all vectors first, without gradients, and then goes through the batch in pieces of 32 queries per GPU. The result is the same as with one large batch. Plain gradient accumulation is not equivalent, because each piece would only see its own negatives.

## Hard negatives

Two come from BM25 and two from the Sandpiper version in service. They are searched again at the start of each epoch from the second on, using the model being trained in place of the one in service. The ranks used are 10 to 60. The top 9 are skipped, since they contain too many passages that are correct but were never marked.

A cross-encoder then scores every negative against its query. Any with a score over 0.85 is removed as a probable false negative. Around 7% of the candidates go this way. If a query is left with fewer than two hard negatives, random passages fill the gap.

## Batches

- Two queries with the same correct passage are never put in one batch.
- Half of the batches come from a single customer collection. Their negatives are harder, because all the texts share a vocabulary.
- Each batch has one language. Mixed batches taught the model to separate languages and not meanings.
- The prefixes for query and passage are added in the data loader, so training cannot be started without them.

## Early stopping

Evaluation runs twice per epoch over 5,000 validation queries and a collection of 400,000 passages. The measure is nDCG@10. Training stops after 2 evaluations without an improvement of at least 0.001. In the runs for 2.1 this happened after epoch 5. The loss is not used for this decision: it jumps up whenever the hard negatives are renewed, and it says little about search quality.

## Seeds

Three seeds: 5, 19 and 31. We release the best of them on validation, with one condition: it may not lead the second one by more than 0.006 in nDCG@10. A larger lead means that something is unstable, and all three are inspected.

## Hardware

16 GPUs on Granite, 13 hours per seed, 624 GPU hours for the three seeds. That includes the renewal of hard negatives, about 50 minutes per epoch, during which the GPUs embed the collection. The cross-encoder filter takes another 40 GPU hours and is run once for the first set of negatives. Later sets are filtered inside the training job.

## Regularization that we do not use

There is no label smoothing and no weight averaging. Neither changed nDCG@10 by more than the difference between seeds. Token dropout on the query side was removed too, as it hurt queries made of identifiers: deleting half of a part number leaves a different part number.

## Problems seen in practice

- **All similarities near 1.** The vectors have collapsed. The normal cause is a learning rate over 1e-4 or a missing warm-up. Stop the run, it does not recover.
- **Good validation, bad search.** Check that the same passages are not in both training and validation. We split by document, never by pair.
- **Slow start of an epoch.** That is the search for hard negatives and not a hang. Look at the log before killing the job.
- **Different results on 8 GPUs.** The global batch must remain 4,096. The job does not check it.

## Release steps

1. Evaluate the chosen seed on the test set, once.
2. Set the similarity limits again. A new version has a different distribution of scores, even if its ranking is almost the same.
3. Export the encoder and compare 1,000 vectors with those of the training code. The cosine must be at least 0.9999.
4. Announce that every index has to be computed again.
