# Murmur 5.0 Error Code Reference

Version 5.0. Updated September 8, 2026. Owner: Aiko Tanabe.

Codes from MU-1000 to MU-1999 come from access, configuration, scheduling, training and tracking. Codes from MU-2000 to MU-2999 come from the registry, the feature store and serving. A code never changes its meaning between versions, although a code can be retired. MU-2200, the shared timeout code, was retired in 5.0 and replaced by two others.

Each error carries a `request_id`. Give that to #murmur-help rather than the text of the message.

## Access

| Code | Cause | Action |
|---|---|---|
| MU-1001 | The request has no token | Run `murmur login`, or check that the job mounts its service account |
| MU-1002 | The token has expired and the session can no longer be refreshed | Log in again; for service accounts, request a new token |
| MU-1003 | The token is well formed but was signed by another environment | You are probably using a test token against production, or the reverse |
| MU-1004 | The token is valid but the role lacks the permission | Ask a workspace admin for the role; logging in again will not help |

## Configuration

| Code | Cause | Action |
|---|---|---|
| MU-1101 | Unknown parameter name | Fix the spelling; the message suggests the closest match |
| MU-1102 | Value outside the allowed range | Correct the value |
| MU-1103 | Parameter was removed in this version | Delete it from `murmur.yaml`; the message names the replacement if there is one |

## Scheduling

| Code | Cause | Action |
|---|---|---|
| MU-1201 | The job asks for more GPUs than the workspace quota allows | Request fewer GPUs or borrow quota from another workspace |
| MU-1202 | The quota is sufficient, but the job waited more than 24 hours for free GPUs | Resubmit with a smaller shape, or try the other cluster |
| MU-1203 | The workspace has used its monthly GPU-hour budget | Only `spot` jobs are accepted until the first of the next month |
| MU-1204 | The job was preempted and has been put back in the queue | None; it resumes by itself |
| MU-1205 | The job was preempted and has no retries left | Resubmit by hand from the last checkpoint |
| MU-1206 | The job reached its maximum runtime | Split the job at a checkpoint |

## Training and tracking

| Code | Cause | Action |
|---|---|---|
| MU-1301 | A checkpoint could not be written | Usually a full project volume; free space and resume |
| MU-1302 | A checkpoint shard failed its checksum when read | Resume from the previous checkpoint and report the node |
| MU-1303 | The checkpoint format is not supported | Convert format v1 with a 4.2 client, then resume |
| MU-1304 | A worker stopped sending heartbeats for 90 seconds | Check the node page; a network fault is more common than a crash |
| MU-1401 | The run does not exist, or is in a workspace you cannot see | Check the run id and the workspace |
| MU-1402 | The run is closed and accepts no more metrics | Reopen within 48 hours, or start a child run |

## Registry

| Code | Cause | Action |
|---|---|---|
| MU-2002 | The model exists but the version does not | List the versions; numbers are never reused |
| MU-2003 | The version is Retired and its artifact has been deleted | Retrain, or ask for the cold copy if the version was under legal hold |
| MU-2004 | The stage change skips a stage | Promote one stage at a time |
| MU-2005 | An approval is missing | The message lists the roles that have not approved |
| MU-2006 | The version has no model card | Attach a card and repeat the promotion |
| MU-2007 | The artifact does not match the checksum in the registry | Upload again; do not edit artifacts in place |

## Feature store

| Code | Cause | Action |
|---|---|---|
| MU-2101 | The feature view does not exist | Check the name and the workspace |
| MU-2102 | The value is later than the freshness limit but still valid | A warning; the value is returned. Tell the owner |
| MU-2103 | The value has passed its time to live | No value is returned. Refresh the view or set `on_expired` |
| MU-2104 | A point-in-time join found no row within the tolerance | The feature is null in that row; raise the tolerance only if the feature changes slowly |
| MU-2105 | The input of a join has no event timestamp column | Name it with `event_ts=` |
| MU-2106 | A backfill overlaps another one that is still running | Wait for it or cancel it |

## Serving

| Code | Cause | Action |
|---|---|---|
| MU-2201 | The request timed out in the batch queue, before reaching the model | Add replicas or lower the batch wait |
| MU-2202 | The request timed out while the model was running | Reduce the input or the batch size, or raise the timeout |
| MU-2203 | The request body is larger than the limit | Send less, or use batch inference |
| MU-2204 | The caller exceeded its rate limit | Honor the `Retry-After` header |
| MU-2205 | No replica is ready | Look at the endpoint page; this often follows a failed model load |
| MU-2206 | The input does not match the model's declared schema | Compare with the signature in the registry |

## Codes that are often confused

MU-1201 and MU-1202 both end with a job that does not start. In the first the scheduler refuses at once, and in the second it accepts and gives up a day later. MU-2102 is the only code on this page that comes with a successful response: the call returns 200 and the code appears in the `warnings` array.

MU-1204 shows up in red in the console even though nothing is wrong. Changing the color is on the list.

HTTP status codes follow the family: access errors return 401 or 403, rate limiting returns 429, timeouts return 504, and a missing object returns 404. The code, not the status, is the stable part.
