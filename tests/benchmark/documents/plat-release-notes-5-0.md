# Murmur 5.0 Release Notes

Released July 14, 2026. Release owner: Aiko Tanabe. Reviewed by Callum Reyes, Henrik Solberg and Priya Raman.

Murmur 5.0 renames things we have wanted to rename for two years, removes everything we had marked as deprecated, and makes safe behavior the default: two replicas, short tokens, small canaries, mandatory model cards. It is a breaking release. Read the upgrade path at the end before you plan anything around it.

## Main features

**New registry stages.** Draft, Candidate, Live and Retired. Only one version per endpoint may be Live, and the registry now enforces it.

**Signed webhooks.** Webhooks leave beta. Each payload carries an HMAC signature, and failed deliveries are retried.

**Separate cancel reasons for timeouts.** A request that dies while waiting in the batch queue and a request that dies during model execution now return different error codes. They used to share one, and people tuned the wrong thing.

**Feature expiry is an error.** Up to 4.2, an online value past its time to live was returned as null. From 5.0 the call fails, unless the feature view sets `on_expired: null`.

**Checkpoint format v3.** Adds a checksum per shard. Format v2 is still readable. Format v1 is not.

**Roles rebuilt.** Six named roles replace the old read, write and admin flags.

## Changed defaults

| Parameter | Old | New |
|---|---|---|
| `serving.request_timeout_ms` | 15000 | 10000 |
| `serving.batch.max_size` | 16 | 32 |
| `serving.batch.max_wait_ms` | 8 | 5 |
| `serving.min_replicas` | 1 | 2 |
| `serving.max_replicas` | 12 | 20 |
| `serving.autoscale.target_utilization` | 0.70 | 0.65 |
| `serving.autoscale.cooldown_s` | 300 | 180 |
| `serving.canary.initial_percent` | 5 | 2 |
| `serving.canary.step_minutes` | 30 | 45 |
| `training.checkpoint_interval_min` | 30 | 20 |
| `training.max_runtime_h` | 120 | 96 |
| `training.retry_limit` | 3 | 2 |
| `features.online_ttl_h` | 48 | 24 |
| `features.freshness_alert_min` | 90 | 60 |
| `features.backfill_parallelism` | 8 | 16 |
| `registry.page_size` | 100 | 50 |
| `registry.keep_archived_days` | 180 | 270 |
| `registry.require_model_card` | false | true |
| `tracking.flush_interval_s` | 15 | 10 |
| `tracking.log_retention_days` | 90 | 60 |
| `auth.token_ttl_min` | 480 | 60 |
| `scheduler.preemption_grace_s` | 180 | 300 |
| `limits.max_payload_mb` | 4 | 6 |

Two of these go against the earlier trend and are deliberate. The retry limit came down because a third attempt succeeded in only 6 percent of cases and held GPUs for hours. The retention of retired artifacts went up because an audit asked for a version that had been deleted five weeks before.

User tokens now last an hour, but the client refreshes them silently for up to 12 hours after login. Service account tokens are not affected.

## Removed

- `murmur push`
- `training.auto_resume`; use `training.resume_policy`
- `serving.legacy_router`
- The stage names None, Staging, Production and Archived
- Reading of checkpoint format v1
- Python 3.10 in the client. Version 3.11 is the minimum.

A configuration file that contains a removed parameter is rejected. It is not ignored.

## Deprecated

The CSV audit export is deprecated in favor of the audit API. `registry.keep_archived_days` will be renamed to match the new stage name; both names will work for at least one minor version.

## Fixed issues

- **MUR-4711**: Large point-in-time joins ran out of memory on the driver. The join is now partitioned by entity key.
- **MUR-4734**: Wrong "current" version on the endpoint page after a rollback.
- **MUR-5190**: Fair-share accounting charged a job for GPUs it had released after shrinking.
- **MUR-5412**: The autoscaler reacted to health checks as if they were user traffic, which kept idle endpoints at two or three replicas.
- **MUR-5535**: A webhook target that answered with a redirect received the payload twice.

## Known issues

- **MUR-5701**: Canary metrics are empty for endpoints that receive fewer than 20 requests per step. The rollout then continues without a comparison. Lengthen the step on quiet endpoints.
- **MUR-5717**: `murmur config diff` does not report parameters set through environment variables.
- **MUR-5726**: Streaming responses are cut when a replica is drained during scale-down. The workaround is `serving.drain_seconds: 120`.

## Upgrade path

Only from 4.2. Installations on 4.0 or 4.1 must reach 4.2 first. Workspaces move one at a time, and a 4.2 control plane stays available in read-only mode until January 31, 2027, so old runs can still be opened. The snapshot allows a return to 4.2 for 14 days after each workspace moves.

Update clients on the same day. A 4.2 client can read from a 5.0 server but every write fails.
