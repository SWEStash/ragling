# Model Serving Guide

Owner: Callum Reyes. For Murmur 5.0. First published July 28, 2026; revised November 10, 2026.

This guide explains how an endpoint behaves and why. The numbers for each model are in the serving profile table, not here. If you are about to change one of them, talk to the owner of the model first.

## The life of a request

1. The gateway checks the token and the rate limit.
2. The request enters the batch queue of one replica, chosen by the shortest queue.
3. A batch leaves the queue when it is full, when the wait time is over, or when the replica is idle.
4. The model runs.
5. The response is sent, or streamed.

The timeout clock starts at step 2 and covers everything after it. The default is 10 seconds. A request that runs out of time in step 2 or 3 returns MU-2201, and in step 4 it returns MU-2202. The first means that you are short of capacity. The second means that the work is too big.

## Autoscaling

The autoscaler looks at the load of each replica every 15 seconds. Load is the number of requests in progress divided by the number the replica can handle at its latency target, as measured in the load test. CPU or GPU percentage plays no part, since a GPU at 100 percent can be perfectly healthy.

- **Up**: when the average has been above the target of 0.65 for 2 checks in a row. It may double the replicas in one step.
- **Down**: when it has been below 0.40 for 10 minutes. One replica at a time, with 180 seconds between steps.

Scaling up is limited by loading time, not by the decision. A CPU model is ready in about 20 seconds. A language model needs 3 to 6 minutes, most of it copying weights. That is why language model endpoints keep spare replicas and do not rely on the autoscaler for sudden peaks.

Known peaks can be scheduled. `murmur endpoint schedule` sets a minimum for a period, for example weekdays from 6:00 to 9:00 a.m.

## Dynamic batching

Batching trades a little latency for much more throughput on a GPU. On a CPU it seldom pays.

How to tune it, in this order:

1. Measure latency with batches of 1. That is your floor.
2. Double the batch size until p95 latency passes 70 percent of its target, then go back one step.
3. Set the wait time to no more than a tenth of the p95 target.

Do not start with the wait time. With steady traffic, batches fill up on their own and the wait hardly matters. With thin traffic, it is pure delay.

Inputs of very different lengths should not share a batch, because short ones are padded to the longest. `serving.batch.bucket_by_length: true` sorts them into 4 buckets. It is on for all text models.

## Rolling out a new version

A version must be a Candidate, and all approvals must be in, before a rollout can start.

| Step | Traffic | Minimum time | Checks |
|---|---|---|---|
| 0 | none, mirrored requests only | 60 min | errors, latency |
| 1 | 2% | 45 min | errors, latency |
| 2 | 10% | 45 min | errors, latency, output drift |
| 3 | 25% | 45 min | same |
| 4 | 50% | 45 min | same |
| 5 | 100% | 24 h watch | same, plus business metrics |

These are the minimums of the platform. The model release policy asks for more on most models, and where the two differ the slower one applies.

A step passes if the error rate is no more than 0.2 percentage points above the current version and p95 latency is no more than 15 percent above it. Drift is compared with a threshold chosen by the model owner.

Rollouts start Monday to Thursday, before 2:00 p.m. Mountain Time, and not during a freeze. An emergency release may skip step 0, but never step 1.

If a step sees fewer than 20 requests there is nothing to compare, and the rollout moves on blindly (MUR-5701). For quiet endpoints, set the step to 4 hours.

## Rolling back

**Automatic.** A failed check halts the rollout. If nobody responds within 10 minutes, all traffic returns to the previous version. After step 5 the automatic path is closed.

**By hand.** `murmur endpoint rollback <name>` moves all traffic in under 30 seconds, provided the previous version is still warm. We keep it warm for 72 hours after a rollout reaches 100 percent. After that, the command still works, but the old version must load first.

Anyone with the Deployer role can roll back, without an approval. Please do it first and explain later. Then:

1. Post in #serving with the endpoint and the reason.
2. The failed version goes back to Draft. It cannot be promoted again; fix it and register a new version.
3. If customers were affected, follow the incident process.

A rollback does not touch features. If the new version needed a new feature view version, the old one must still be running. Keep both for at least a week.

## Draining and restarts

A replica that is going away stops taking requests and has 30 seconds to finish the open ones. Streaming endpoints need more: set `serving.drain_seconds: 120`, otherwise long answers are cut (MUR-5726). This is already done for the Plover endpoints.

Endpoints are restarted every Wednesday night for image updates, one replica at a time. If you run a single replica you will be asked to confirm, and the endpoint will be briefly down.

## Load tests

Run one before the first rollout, when the model grows by more than 20 percent, or when the instance type changes. Use recorded traffic at 1.5 times the highest hour of the past month, for 30 minutes. Results are valid for 6 months.
