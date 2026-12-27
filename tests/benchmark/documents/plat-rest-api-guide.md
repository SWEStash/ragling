# Murmur REST API Guide: Registry and Inference

For Murmur 5.0. Published July 21, 2026. Owners: Aiko Tanabe (registry), Callum Reyes (inference).

Most people should use the Python client. This guide is for the cases where that is not possible: a Go service, a build pipeline, a customer integration behind our gateway.

There are two base addresses, and mixing them up is the most common mistake:

- Registry: `https://murmur.quillmere.internal/api/v5`
- Inference: `https://infer.quillmere.internal/v5`

The `/api/v4` paths were switched off with 5.0 and return 410.

## Authentication

Send `Authorization: Bearer <token>`. Services obtain a token by posting their account id and secret to `/auth/token`. The token is valid for 24 hours. The account secret must be rotated every 90 days; two secrets can be active at once so that rotation needs no downtime.

User tokens also work, but they last only an hour outside the client, because plain HTTP calls do not refresh them. Do not build anything on a user token.

Inference calls need the header `X-Murmur-Workspace` too. Registry calls take the workspace from the token.

## Rate limits

| API | Limit | Counted per | Burst |
|---|---|---|---|
| Registry, reads | 600 per minute | service account | 100 |
| Registry, writes | 60 per minute | service account | 10 |
| Inference, online | 50 per second | service account and endpoint | 100 |
| Inference, batch jobs | 20 submissions per hour | workspace | none |

Every response carries `X-RateLimit-Remaining`. Over the limit you get status 429 with code MU-2204 and a `Retry-After` header in seconds. An online inference limit can be raised to 400 per second by asking Callum Reyes, with a load test attached. Registry limits are not negotiable; if you are hitting them you are polling, and you want a webhook.

## Pagination

List calls return `items` and `next_cursor`. Pass the cursor back as `?cursor=`. When it is null you have reached the end. The page size is 50 and can be raised to 200 with `?limit=`.

A cursor expires after 15 minutes. Offsets are not supported: they gave duplicates when someone registered a version while you were listing.

## Registry calls

| Method and path | Purpose |
|---|---|
| `GET /models` | List models in the workspace |
| `GET /models/{name}/versions` | List versions, newest first |
| `POST /models/{name}/versions` | Register a version; returns an upload address valid for 30 minutes |
| `POST /models/{name}/versions/{v}/stage` | Request a stage change |
| `GET /models/{name}/live` | The Live version, the call that deployment tools want |

Creating a version accepts an `Idempotency-Key` header. Keys are remembered for 24 hours. A repeat with the same key and the same body returns the first answer, and a repeat with a different body returns 409.

A stage change returns 202, not 200, because it may wait for approvals. Watch the webhook or read the version until `pending_stage` is null.

## Inference calls

`POST /endpoints/{name}/predict` takes `{"inputs": [...]}` with at most 256 items and 6 MB. Larger work goes to `POST /endpoints/{name}/batches`, which reads its input from a storage path and writes results next to it.

For streaming, add `Accept: text/event-stream`. Only the language model endpoints support it. The last event has the type `done` and contains the token counts.

The response header `X-Murmur-Model-Version` names the version that answered. During a canary it can differ between two calls, so log it.

## Webhooks

Register a URL under `POST /webhooks` with the events you want: `version.created`, `version.stage_changed`, `endpoint.rollout_halted` or `endpoint.rolled_back`.

Each delivery has the header `X-Murmur-Signature`, an HMAC-SHA256 of the raw body using your webhook secret. Compute it before parsing the JSON. Reject deliveries whose `X-Murmur-Timestamp` is more than 5 minutes old.

Answer with any 2xx within 10 seconds. Otherwise we try again after 1, 5, 30, 120 and 480 minutes: 6 attempts in total, counting the first. After that the event is marked as failed and can be sent again from the console for 7 days. A webhook that fails for 3 days in a row is disabled, and its owner gets a message.

Order is not guaranteed. Use `sequence` inside the payload, which increases per model.

## Error bodies

All errors have one shape:

```json
{
  "error": {
    "code": "MU-2004",
    "message": "Cannot move from Draft to Live",
    "request_id": "req_8f21c0",
    "details": {"allowed": ["Candidate"]}
  }
}
```

Branch on `code`. The message is for people and we do change it. `details` is optional and differs per code. A warning is not an error: it arrives with status 200, in a top-level `warnings` array.

Retry on 429, 502, 503 and 504, with jitter. Never retry a 504 from a language model endpoint without lowering the maximum output length first, since the second attempt will take just as long.

## Versioning

The number in the path is the major version of the platform. Fields can be added at any time, so ignore the ones you do not know. We remove or rename fields only in a major version, with at least 6 months of notice.
