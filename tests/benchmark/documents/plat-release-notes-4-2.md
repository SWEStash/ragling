# Murmur 4.2 Release Notes

Released January 20, 2026. Release owner: Aiko Tanabe. Contributors: Callum Reyes (serving), Henrik Solberg (scheduler), Beatrice Nolan (audit export).

Version 4.2 is the last planned release of the 4 series. It hardens what 4.1 introduced and prepares some names and behaviors that will change in the next major version. If you are deciding whether to take it: yes, because the next major version can be reached only from here.

## New in this version

- **Automatic rollback of canaries.** A halted canary returns to the previous version after 15 minutes if nobody acts. The steps are now 5, 25, 50 and 100 percent.
- **Fair-share scheduling.** Within a queue, the workspace that has used the fewest GPU hours over the past 7 days goes first. Strict first-in, first-out ordering is gone.
- **Resume policy.** `training.resume_policy` accepts `never`, `same_node_type` and `any`. It takes precedence over `training.auto_resume` when both are set.
- **Model cards in the registry.** A version can carry a model card, and `registry.require_model_card` can make it mandatory. It is false by default in 4.2.
- **Audit export.** Workspace admins can export the audit log as CSV for up to 90 days at a time.
- **Webhooks, in beta.** The registry can call a URL when a version changes stage. Payloads are not signed in this version, so do not use them to trigger deployments.

## Changed defaults

This is the longest list we have published. We went through each parameter with real usage from the fall.

| Parameter | 4.1 | 4.2 |
|---|---|---|
| `serving.request_timeout_ms` | 20000 | 15000 |
| `serving.batch.max_wait_ms` | 10 | 8 |
| `serving.autoscale.target_utilization` | 0.75 | 0.70 |
| `serving.autoscale.cooldown_s` | 600 | 300 |
| `serving.canary.initial_percent` | 10 | 5 |
| `training.checkpoint_interval_min` | 45 | 30 |
| `training.max_runtime_h` | 168 | 120 |
| `training.retry_limit` | 2 | 3 |
| `features.online_ttl_h` | 72 | 48 |
| `features.freshness_alert_min` | 120 | 90 |
| `features.backfill_parallelism` | 4 | 8 |
| `registry.keep_archived_days` | 365 | 180 |
| `auth.token_ttl_min` | 720 | 480 |
| `scheduler.preemption_grace_s` | 120 | 180 |
| `limits.max_payload_mb` | 2 | 4 |

`serving.batch.max_size` stays at 16. We tested 32 and it helped only the two endpoints that had already set it.

The new runtime limit affects long jobs. A job that needs more than five days should be split at a checkpoint or should request an exception from Henrik Solberg before it starts. A running job cannot be extended.

## Deprecated

`training.auto_resume` will be removed in the next major version. So will `murmur push`, `serving.legacy_router`, and the registry stage names None, Staging, Production and Archived. We have not finalized the new stage names. Code that compares stage names as strings should move to the `stage_order` field, which is available now.

Nothing was removed in 4.2.

## Fixed issues

- **MUR-3902**: The console showed a zero traffic share for halted canaries.
- **MUR-3919**: Duplicate freshness alerts for shared feature views.
- **MUR-4333**: A job preempted while writing a checkpoint could later resume from the incomplete one. The manifest is now written last, and a checkpoint without a manifest is ignored.
- **MUR-4560**: The autoscaler could go above `serving.max_replicas` by one when two metrics fired in the same interval.
- **MUR-4688**: Backfills started from the console ignored the parallelism setting and always used one worker.

## Known issues

- **MUR-4711**: Point-in-time joins on more than 40 feature views run out of memory on the driver. Split the join in two and merge the results on the entity key.
- **MUR-4734**: After a rollback, the endpoint page shows the version that failed as "current" until the page is reloaded. The served version is correct.
- Fair-share usage starts from zero at the upgrade, so expect one odd week in the queues.

## Upgrade path

From 4.1 directly. From 4.0, install 4.1 first and leave it running for at least one full day, so that the freshness tables are filled.

1. Run `murmur config diff --target 4.2` in every project and pin what you cannot accept.
2. Drain interactive sessions. Batch jobs continue.
3. Upgrade the control plane, about 12 minutes of read-only registry.
4. Upgrade the client to 4.2. A 4.1 client works but cannot set a resume policy.

The upgrade can be undone for 14 days with the snapshot taken in step 3.

## Support

Version 4.1 receives fixes until July 31, 2026. Version 4.2 receives security fixes until January 31, 2027.
