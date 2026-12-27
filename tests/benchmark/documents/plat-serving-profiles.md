# Serving Profile Table

Owner: Callum Reyes. Effective October 1, 2026. Reviewed each quarter; next review January 2027.

Each production endpoint has a row here, and the values are applied to it as workspace settings. They win over the platform defaults. If an endpoint behaves in a way that the configuration reference does not explain, the reason is almost always on this page.

## Instance types

| Instance type | Hardware | Cluster |
|---|---|---|
| `cpu-std-8` | 8 vCPU, 32 GB | Denver and Pittsburgh |
| `cpu-mem-16` | 16 vCPU, 128 GB | Denver |
| `gpu-1x48` | 1 GPU with 48 GB | Basalt |
| `gpu-1x80` | 1 GPU with 80 GB | Granite |

## Capacity

| Endpoint | Instance type | Replicas, min to max | Max batch | Batch wait | Memory per replica |
|---|---|---|---|---|---|
| heron-s | `cpu-std-8` | 4 to 16 | 8 | 4 ms | 3 GB |
| heron-l | `gpu-1x48` | 2 to 6 | 64 | 3 ms | 11 GB |
| tern-2 | `gpu-1x48` | 2 to 4 | 128 | 20 ms | 16 GB |
| gannet | `cpu-mem-16` | 6 to 24 | 1 (off) | none | 46 GB |
| plover-7b | `gpu-1x80` | 3 to 10 | 24 | 15 ms | 64 GB |
| plover-13b | `gpu-1x80` | 2 to 4 | 12 | 15 ms | 76 GB |
| sandpiper | `cpu-std-8` | 3 to 12 | 16 | 4 ms | 5 GB |

Memory is the limit after which the replica is restarted, not the typical use. For the Plover endpoints it includes the space reserved for the attention cache, which is why it looks out of proportion to the weights.

## Latency targets and timeouts

Targets are measured at the gateway over 5-minute windows. For the Plover endpoints the figure is time to the first token; the timeout covers the complete answer.

| Endpoint | p50 target | p95 target | Request timeout | Load test date |
|---|---|---|---|---|
| heron-s | 18 ms | 45 ms | 2 s | August 26, 2026 |
| heron-l | 14 ms | 32 ms | 2 s | August 27, 2026 |
| tern-2 | 60 ms | 180 ms | 10 s (default) | September 2, 2026 |
| gannet | 9 ms | 24 ms | 250 ms | September 9, 2026 |
| plover-7b | 380 ms | 900 ms | 60 s | September 16, 2026 |
| plover-13b | 620 ms | 1,500 ms | 90 s | September 17, 2026 |
| sandpiper | 12 ms | 35 ms | 1 s | August 26, 2026 |

A page goes out when p95 stays above its target for 15 minutes. p50 is reported but never pages anyone.

## Notes per endpoint

**heron-s and heron-l.** Batching is on for heron-s even though it runs on CPU. It is one of two exceptions; tickets arrive in bursts from customer mailboxes, and small batches gave 30 percent more throughput. The two endpoints accept the same input, and callers choose by name. There is no automatic fallback from one to the other.

**tern-2.** Traffic is almost entirely scheduled. A minimum of 4 replicas is set from 4:45 to 7:00 a.m. Mountain Time, after the daily sales features land; outside that period, 2 are enough. The large batch is fine because nobody waits for a single forecast.

**gannet.** The graph features are held in memory, hence the big instance and the high memory limit. Batching is off: the target leaves no room for waiting. If a request does not finish in 250 ms the payment gateway applies the customer's own fallback rule. Minimum replicas are 6 so that losing an entire rack leaves at least 4.

**plover-7b.** Streaming, with 120 seconds to drain. At most 2,048 output tokens per request.

**plover-13b.** Limited preview. Every preview customer gets separate replicas, and the row describes one such deployment. Streaming, with the same 120 seconds to drain. The batch is half that of the smaller model because the attention cache takes most of the memory left after loading the weights.

**sandpiper.** The second CPU endpoint with batching. Bulk embedding jobs must not use it; submit them as batch inference, where the maximum batch is 256.

The tern-1 row was deleted when that endpoint was switched off on June 30, 2026.

## GPU use at full scale

| Cluster | Serving GPUs available | Used at minimum | Used at maximum |
|---|---|---|---|
| Basalt | 16 | 4 | 10 |
| Granite | 32 | 5 | 14 |

The Granite row counts one plover-13b deployment.

The gap on Granite is intentional. It covers a complete second copy of plover-7b during a rollout, and spot jobs use it at night.

## Changing a profile

1. Open a change in the `serving-profiles` repository with the reason and a load test less than 6 months old.
2. The model owner and the serving lead both approve.
3. The change is applied at the next Wednesday restart. For something urgent, Callum can apply it at once, but the pull request must follow within one business day.

Raising the maximum of a GPU endpoint also needs Henrik Solberg, since it takes capacity from the cluster. Lowering a latency target is never urgent. Raising one because it is being missed is not a fix, and such a request will be sent back with a question.
