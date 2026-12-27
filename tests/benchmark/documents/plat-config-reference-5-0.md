# Murmur 5.0 Configuration Reference

Applies to Murmur 5.0, released July 14, 2026. Document date: July 16, 2026. Maintained by Aiko Tanabe.

Project settings live in `murmur.yaml`. Environment variables use the prefix `MURMUR_`, upper case, with a double underscore for each dot.

## Order of precedence

Locked workspace settings come first, then command line flags, environment variables, `murmur.yaml`, ordinary workspace settings and finally the defaults on this page. A workspace admin can lock any parameter. A locked value cannot be overridden from a project, and an attempt to do so is reported at submission.

Unknown and removed parameters are errors in 5.0. So are values outside the range.

## Serving

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `serving.request_timeout_ms` | 10000 | 100 to 120000 | Total time allowed for a request, queue included |
| `serving.batch.enabled` | true on GPU, false on CPU | true, false | Groups concurrent requests |
| `serving.batch.max_size` | 32 | 1 to 256 | Largest batch sent to the model |
| `serving.batch.max_wait_ms` | 5 | 0 to 200 | Longest wait for a batch to fill |
| `serving.min_replicas` | 2 | 0 to 20 | Lower bound for the autoscaler; 0 allows scale to zero |
| `serving.max_replicas` | 20 | 1 to 64 | Upper bound for the autoscaler |
| `serving.autoscale.target_utilization` | 0.65 | 0.30 to 0.90 | Load per replica that the autoscaler aims for |
| `serving.autoscale.cooldown_s` | 180 | 30 to 3600 | Pause between two scale-down steps |
| `serving.canary.initial_percent` | 2 | 1 to 50 | Traffic share of the first canary step |
| `serving.canary.step_minutes` | 45 | 5 to 1440 | Duration of each canary step |
| `serving.drain_seconds` | 30 | 0 to 600 | Time a replica has to finish open requests before it stops |

A minimum of 1 is allowed but the console marks the endpoint as "single replica", and it is skipped by rolling restarts unless you confirm.

## Training and scheduling

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `training.checkpoint_interval_min` | 20 | 5 to 240 | Minutes between checkpoints |
| `training.keep_checkpoints` | 5 | 1 to 50 | Checkpoints kept per run, newest first |
| `training.max_runtime_h` | 96 | 1 to 168 | Hours after which a job is stopped |
| `training.retry_limit` | 2 | 0 to 5 | Automatic restarts after a failure; preemptions are counted too |
| `training.resume_policy` | `same_node_type` | `never`, `same_node_type`, `any` | Where a restarted job may resume |
| `scheduler.default_priority` | `standard` | `spot`, `standard`, `urgent` | Priority of jobs that do not name one |
| `scheduler.preemption_grace_s` | 300 | 30 to 900 | Time between the stop signal and the kill |

A cluster can set its own value for the grace period and for the runtime of each queue. The cluster value is used whenever there is one for the grace period; for the runtime, the lower number is used.

`urgent` needs a reason in the submission and is reviewed on Fridays by Henrik Solberg.

## Feature store

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `features.online_ttl_h` | 24 | 1 to 168 | Age at which an online value expires; reading it is an error unless the view says otherwise |
| `features.freshness_alert_min` | 60 | 5 to 1440 | Delay that triggers an alert to the owner |
| `features.join_tolerance_h` | 24 | 0 to 720 | How far back a point-in-time join may look |
| `features.backfill_parallelism` | 16 | 1 to 64 | Partitions processed at once in a backfill |
| `features.max_backfill_days` | 400 | 1 to 1100 | Longest date range accepted in one backfill |

The last one is new. Before it existed, a single request for six years of history could fill the queue for everyone.

## Registry and tracking

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `registry.page_size` | 50 | 1 to 200 | Items per page in list calls |
| `registry.keep_archived_days` | 270 | 90 to 1825 | Days before a retired artifact is deleted |
| `registry.require_model_card` | true | true, false | Blocks promotion past Draft without a model card |
| `registry.webhook_max_attempts` | 6 | 1 to 10 | Delivery attempts per webhook event |
| `tracking.flush_interval_s` | 10 | 1 to 300 | Seconds between metric uploads |
| `tracking.log_retention_days` | 60 | 7 to 365 | Days that raw logs are kept; metrics are kept forever |

`registry.require_model_card` can be set to false only by a platform admin, and only for a sandbox workspace.

## Access and limits

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `auth.token_ttl_min` | 60 | 15 to 480 | Life of a user token |
| `auth.session_max_h` | 12 | 1 to 24 | How long the client may refresh a user token after login |
| `auth.service_token_ttl_h` | 24 | 1 to 72 | Life of a service account token |
| `limits.max_payload_mb` | 6 | 1 to 32 | Largest request body for inference |

All four are workspace settings. Putting them in a project file is an error.

## Checking the result

`murmur config show --effective` prints each value and its source. `murmur config diff --target 5.0` compares a 4.2 project with the new defaults, with one gap: values that come from environment variables are not listed (MUR-5717).

If a service has an entry in the serving profile table, that entry is applied as workspace settings for its endpoint. Look there before you conclude that a default is broken.
