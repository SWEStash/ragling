# Murmur 4.1 Release Notes

Released August 19, 2025. Release owner: Aiko Tanabe.

This release is about shipping models with less fear. The main feature is canary rollout, which the serving team has been running by hand with two endpoints and a spreadsheet of traffic weights since last fall. The second theme is feature freshness: the store can finally tell you that a value is late instead of quietly handing it over.

## Highlights

### Canary rollouts

A new model version can take a small share of an endpoint's traffic before it takes all of it. In 4.1 the steps are fixed at 10, 50 and 100 percent. The first step is set by `serving.canary.initial_percent` and each step lasts `serving.canary.step_minutes`, which is 30 minutes by default. If the error rate of the new version is more than twice that of the old one, the rollout halts and waits for a person. It does not go back on its own yet.

### Freshness alerts

Each feature view can declare how late its data may be. When it is later than `features.freshness_alert_min`, the owner gets a message in the team channel. The default is 120 minutes. This is an alert only: requests continue to receive the late value.

### Archived model versions are cleaned up

Model versions in the Archived stage are deleted after `registry.keep_archived_days`, 365 by default. The metadata row stays forever; only the artifact goes.

### Smaller things

- Runs can be grouped under a parent run, useful for sweeps.
- `murmur logs --follow` reconnects after a network drop.
- The registry stores a free-text reason with each stage change.

## Changed defaults

| Parameter | Before | From 4.1 | Why |
|---|---|---|---|
| `serving.request_timeout_ms` | 30000 | 20000 | no healthy endpoint needed more than 12 seconds |
| `serving.batch.max_size` | 8 | 16 | better GPU use at the same tail latency |
| `serving.batch.max_wait_ms` | 25 | 10 | the old wait dominated latency on quiet endpoints |
| `serving.autoscale.target_utilization` | 0.80 | 0.75 | more headroom during scale-up |
| `training.checkpoint_interval_min` | 60 | 45 | preempted jobs lost too much work |
| `training.retry_limit` | 1 | 2 | most second failures were node faults |
| `tracking.flush_interval_s` | 30 | 15 | live charts lagged |
| `auth.token_ttl_min` | 1440 | 720 | security review |
| `scheduler.preemption_grace_s` | 60 | 120 | sharded checkpoints take longer to write |

Projects that pin any of these keep their pinned value. `murmur config diff` lists the ones that will move.

## Deprecations and removals

The redirect from the old feature store address is gone. Three scheduled jobs were still calling it in July, and their owners have been told.

`training.auto_resume` is deprecated. It takes only true or false, and we need to express "resume, but only on the same node type". A replacement will come in a later release. `murmur push` remains deprecated and still works.

The client drops Python 3.9. Use 3.10 or later.

## Fixed issues

- **MUR-3331**: Dynamic batching no longer holds a lone request for the whole wait time on CPU endpoints. A batch is released as soon as the queue is empty.
- **MUR-3618**: Point-in-time joins compared timestamps in the server's time zone when the input column had no zone. They are now read as UTC, and a warning is logged.
- **MUR-3755**: Deleting a workspace member did not end that person's active sessions.
- **MUR-3871**: Resuming from a sharded checkpoint with a different number of workers failed with a misleading out-of-memory message.

MUR-3340, the slow run comparison page, is improved but not closed. It now copes with about 500 runs.

## Known issues

- **MUR-3902**: If a canary is halted while the endpoint is scaling down, the traffic split can show 0 percent in the console although the canary is still receiving requests. The API returns the true split.
- **MUR-3919**: Freshness alerts are sent twice for feature views that are shared between workspaces.

## Upgrade path

Upgrade from 4.0 only. From 3.8, install 4.0 first; there is no direct route.

Unlike the last release, running training jobs survive: they keep the 4.0 worker image until they end. Endpoints restart one replica at a time, so an endpoint with a single replica will be down for as long as its model takes to load. Set `serving.min_replicas` to 2 for the day if that matters.

The database change is small and took under 4 minutes in rehearsal. The upgrade can be undone for 10 days. After that, the cleanup of archived versions may have removed artifacts that the older version still expects to find.

## Support

Version 4.0 receives fixes until February 28, 2026. If you hold an endpoint with a contractual latency target, talk to Callum Reyes before turning on canaries, because during a rollout two versions share the same replica budget.
