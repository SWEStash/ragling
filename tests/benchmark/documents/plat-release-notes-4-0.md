# Murmur 4.0 Release Notes

Released March 11, 2025. Release owner: Aiko Tanabe. Serving changes reviewed by Callum Reyes, cluster changes by Henrik Solberg.

Murmur 4.0 is the first version where training, the registry, the feature store and serving share one control plane. Before this, the feature store ran as its own service with its own login, and a job that needed features and a model artifact had to hold two sets of credentials. Most of the work in this release is that merge. The visible features are fewer than usual, and we would rather say so than pad the list.

## What is new

**Single control plane.** One API server, one database, one audit log. The old feature store address keeps answering with a redirect until version 4.1 ships.

**Workspaces.** Every run, model and feature view now belongs to a workspace. We created `lang`, `forecast`, `fraud`, `rai` and `infra` during the upgrade and assigned existing objects by the owner's team. About 40 orphaned objects went to `infra`; claim yours by asking Henrik.

**Dynamic batching.** Endpoints can now group requests that arrive close together. It is switched on for GPU endpoints and off for CPU endpoints. CPU owners can opt in with `serving.batch.enabled: true`, but read the known issues first.

**Checkpoint format v2.** Checkpoints are written in shards with a manifest file. Format v1 checkpoints can still be read.

**Python client.** The client needs Python 3.9 or later.

## Changed defaults

These apply to any project that does not set the value itself. The left column of numbers is what 3.8 shipped with.

| Parameter | 3.8 | 4.0 |
|---|---|---|
| `serving.request_timeout_ms` | 60000 | 30000 |
| `serving.batch.max_size` | 4 | 8 |
| `serving.batch.max_wait_ms` | 50 | 25 |
| `serving.autoscale.target_utilization` | 0.85 | 0.80 |
| `training.checkpoint_interval_min` | 120 | 60 |
| `features.online_ttl_h` | 168 | 72 |
| `auth.token_ttl_min` | 10080 | 1440 |
| `scheduler.preemption_grace_s` | 30 | 60 |

The token change will be noticed first. A token used to last a week and now lasts a day, so a notebook left open since Monday will fail on Tuesday. Run `murmur login` again; nothing is lost.

The shorter time to live in the online feature store was a cost decision. We found that values older than three days were being served almost only to test endpoints.

## Deprecated

- `murmur push` is deprecated in favor of `murmur model register`. It prints a warning and still works.
- `serving.legacy_router` exists so that teams can fall back to the 3.x request router. It is off by default and will be removed in a later major version.
- Checkpoint format v1 is deprecated for reading and can no longer be written.

## Removed

- The `murmur-fs` command line tool. Use `murmur features`.
- Personal API keys. Automated jobs must use a service account. We contacted the 11 people whose keys were still in use.
- Support for Python 3.8 in the client.

## Fixed issues

- **MUR-3107**: Two jobs submitted in the same second could be given the same run id, and the second overwrote the first one's logs.
- **MUR-3144**: The registry accepted an artifact upload that had been cut short. Uploads are now compared with the declared size.
- **MUR-3188**: Autoscaling counted replicas that were still loading as ready, so an endpoint could stop scaling too early.
- **MUR-3203**: Killing a multi-node job left worker processes holding GPU memory on all nodes except the first.
- **MUR-3219**: Feature view names with a capital letter could be created but never read.

## Known issues

- **MUR-3331**: Dynamic batching on CPU endpoints can hold a single request for the full wait time even when no other traffic arrives. Keep batching off for low-traffic CPU endpoints.
- **MUR-3340**: The run comparison page times out above 200 runs. Filter by tag, or compare through the client.
- Workspace names cannot be changed after creation. This is a design limit, not a bug, and we have no date for lifting it.

## Upgrade path

Version 4.0 can be installed only over 3.8. Installations on 3.6 or 3.7 must go to 3.8 first, because the workspace assignment script reads an owner column that 3.8 added.

1. Finish or stop running jobs. Jobs do not survive this upgrade.
2. Back up the control database. The migration takes about 25 minutes for ours.
3. Run `murmur-admin upgrade --to 4.0`.
4. Create service accounts for anything that used a personal key.
5. Restart notebooks and log in again.

Going back is possible for 7 days, as long as no checkpoint in format v2 needs to be kept. Version 3.8 cannot read them.

## Support

Version 3.8 receives security fixes until September 30, 2025. Questions go to #murmur-help; please include the run id or the endpoint name, not a screenshot of the error.
