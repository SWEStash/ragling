# Murmur 4.2 Configuration Reference

Applies to Murmur 4.2, released January 20, 2026. Document date: January 22, 2026. Maintained by Aiko Tanabe.

Settings live in `murmur.yaml` at the root of a project. A setting can also come from an environment variable: upper case, dots replaced by double underscores, prefix `MURMUR_`. So `serving.min_replicas` becomes `MURMUR_SERVING__MIN_REPLICAS`.

## Order of precedence

From strongest to weakest:

1. Flags on the command line
2. Environment variables
3. `murmur.yaml` in the project
4. Workspace settings, edited by a workspace admin
5. The defaults below

A value outside its range stops the job before it is queued. Unknown parameters only produce a warning in 4.2, which means a typo is easy to miss. Run `murmur config check --strict` in your pipeline to turn those warnings into failures.

## Serving

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `serving.request_timeout_ms` | 15000 | 100 to 120000 | Total time allowed for a request, queue included |
| `serving.batch.enabled` | true on GPU, false on CPU | true, false | Groups concurrent requests |
| `serving.batch.max_size` | 16 | 1 to 128 | Largest batch sent to the model |
| `serving.batch.max_wait_ms` | 8 | 0 to 200 | Longest wait for a batch to fill |
| `serving.min_replicas` | 1 | 0 to 12 | Lower bound for the autoscaler; 0 allows scale to zero |
| `serving.max_replicas` | 12 | 1 to 48 | Upper bound for the autoscaler |
| `serving.autoscale.target_utilization` | 0.70 | 0.30 to 0.95 | Load per replica that the autoscaler aims for |
| `serving.autoscale.cooldown_s` | 300 | 30 to 3600 | Pause between two scale-down steps |
| `serving.canary.initial_percent` | 5 | 1 to 50 | Traffic share of the first canary step |
| `serving.canary.step_minutes` | 30 | 5 to 1440 | Duration of each canary step |
| `serving.drain_seconds` | 30 | 0 to 600 | Time a replica has to finish open requests before it stops |
| `serving.legacy_router` | false | true, false | Uses the 3.x router. Deprecated |

Scale to zero is supported only for CPU endpoints. On a GPU endpoint, a minimum of 0 is read as 1 and a warning is logged.

## Training and scheduling

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `training.checkpoint_interval_min` | 30 | 5 to 240 | Minutes between checkpoints |
| `training.keep_checkpoints` | 5 | 1 to 50 | Checkpoints kept per run, newest first |
| `training.max_runtime_h` | 120 | 1 to 168 | Hours after which a job is stopped |
| `training.retry_limit` | 3 | 0 to 5 | Automatic restarts after a failure or preemption |
| `training.resume_policy` | `same_node_type` | `never`, `same_node_type`, `any` | Where a restarted job may resume |
| `training.auto_resume` | true | true, false | Older switch, ignored when a resume policy is set. Deprecated |
| `scheduler.default_priority` | `normal` | `low`, `normal`, `high` | Priority of jobs that do not name one |
| `scheduler.preemption_grace_s` | 180 | 30 to 900 | Time between the stop signal and the kill |

Queue limits set on a cluster win when they are lower than `training.max_runtime_h`. The scheduler does not tell you this at submission time.

## Feature store

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `features.online_ttl_h` | 48 | 1 to 168 | Age at which an online value expires; an expired value is returned as null |
| `features.freshness_alert_min` | 90 | 5 to 1440 | Delay that triggers an alert to the owner |
| `features.join_tolerance_h` | 24 | 0 to 720 | How far back a point-in-time join may look |
| `features.backfill_parallelism` | 8 | 1 to 32 | Partitions processed at once in a backfill |

## Registry and tracking

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `registry.page_size` | 100 | 1 to 500 | Items per page in list calls |
| `registry.keep_archived_days` | 180 | 30 to 1825 | Days before an archived artifact is deleted |
| `registry.require_model_card` | false | true, false | Blocks the Production stage without a model card |
| `tracking.flush_interval_s` | 15 | 1 to 300 | Seconds between metric uploads |
| `tracking.log_retention_days` | 90 | 7 to 365 | Days that raw logs are kept; metrics are kept forever |

## Access and limits

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `auth.token_ttl_min` | 480 | 15 to 1440 | Life of a user token |
| `auth.service_token_ttl_h` | 24 | 1 to 72 | Life of a service account token |
| `limits.max_payload_mb` | 4 | 1 to 16 | Largest request body for inference |

The last two are workspace settings. A project file that sets them is accepted, but the values have no effect.

## Example

A project that runs a small CPU endpoint and wants scale to zero overnight:

```yaml
serving:
  min_replicas: 0
  max_replicas: 4
  request_timeout_ms: 5000
training:
  resume_policy: any
```

After any change, `murmur config show --effective` prints the final value of each parameter and the layer that it came from. Attach that output to support questions. It ends most conversations quickly.
