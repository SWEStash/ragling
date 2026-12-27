# Migrating a Workspace from Murmur 4.2 to 5.0

Published June 16, 2026. Owner: Henrik Solberg, with Aiko Tanabe. Audience: workspace admins and anyone who owns a pipeline.

Workspaces move one at a time. During the move, the old control plane keeps serving traffic, and endpoints switch at the end. Expect one working day for a small workspace and two for a large one. Most of that is testing.

## Schedule

| Workspace | Migration day | Admin in charge | Last day to go back |
|---|---|---|---|
| `infra` (pilot, release candidate) | June 23, 2026 | Henrik Solberg | July 7, 2026 |
| `fraud` | July 14, 2026 | Diego Arriaga | July 28, 2026 |
| `rai` | August 4, 2026 | Priya Raman | August 18, 2026 |
| `lang` | August 18, 2026 | Marcus Oller | September 1, 2026 |
| `forecast` | September 1, 2026 | Lucia Ferrer | September 15, 2026 |

Fraud goes on release day on purpose. The payment endpoint has the least tolerance for surprises, and the team wants as many quiet months as possible between the move and the holiday season. Its traffic is switched in the evening.

## Two weeks before

- Confirm that you are on 4.2. There is no route from an earlier version.
- Convert old checkpoints. Anything in format v1 becomes unreadable. `murmur checkpoint convert --to v2` runs only with the 4.2 client, so do it now. Format v2 needs no conversion.
- Move jobs and images to Python 3.11.
- Search your code for the old stage names and for `murmur push`.
- Write a model card for each version that is in production. Without one, the version will migrate, but you will be unable to promote its successor.

## Names that change

| 4.2 | 5.0 |
|---|---|
| Stage None | Draft |
| Stage Staging | Candidate |
| Stage Production | Live |
| Stage Archived | Retired |
| Priority `low` | `spot` |
| Priority `normal` | `standard` |
| Priority `high` | `urgent` |
| `murmur push` | `murmur model register` |
| `training.auto_resume: true` | `training.resume_policy: any` |
| `training.auto_resume: false` | `training.resume_policy: never` |

Two warnings. First, `spot` is not merely a new name for `low`: a spot job can be preempted by any other job, while a low-priority job could be preempted only by a high one. Do not translate automatically. Second, if more than one version of a model is in Production, which 4.2 allowed, only the one that receives traffic becomes Live. The others become Candidate.

## Defaults to review

Run `murmur config diff --target 5.0`. The full list will be in the release notes; in rehearsals these were the ones that hurt:

- The request timeout is now shorter. Endpoints for language models need their own value.
- The minimum is two replicas. This doubles the cost of small test endpoints; set 1 or 0 where that is acceptable.
- User tokens are much shorter, which breaks scripts that copied a token into a file. Switch to a service account.
- Expired features raise an error instead of returning null. If your model depended on nulls, set `on_expired: null` in the feature view before the move.

The diff does not see environment variables. Look through your job definitions by hand.

## Migration day

1. **8:00 a.m.** Announce in #murmur-help. The admin sets the workspace to read-only on 4.2.
2. Let running jobs finish or checkpoint. Jobs do not carry over; they must be resubmitted on 5.0.
3. Take the snapshot: `murmur-admin snapshot --workspace <name>`. For `lang` it took 50 minutes in rehearsal, and under 10 for the others.
4. Run `murmur-admin migrate --workspace <name> --dry-run`. It must end with zero blocking findings. Warnings are acceptable if you can explain them.
5. Run it again without `--dry-run`.
6. Assign the new roles. The tool gives everyone Viewer or Experimenter, based on the old flags. Deployer and the approving roles are never assigned automatically.
7. Start each endpoint on 5.0 without traffic. Replay one hour of recorded requests and compare outputs. Differences above 0.1 percent of requests need an explanation.
8. Switch traffic, one endpoint at a time, 30 minutes apart.
9. Turn on scheduled jobs again. Do this last, or you will have two copies of the nightly run.

## Webhooks and API clients

The address changes from `/api/v4` to `/api/v5`. Webhooks have to be registered again, because each one now needs a secret. Receivers must check the signature. Beta webhooks from 4.2 do not migrate.

The default page size is smaller. A client that reads only the first page and ignores the cursor will silently lose items. We found two of our own tools doing this.

## Going back

Up to 14 days after the migration day, `murmur-admin restore --workspace <name>` brings back the snapshot. You lose everything registered on 5.0 since then, and checkpoints written in format v3 cannot be read by 4.2. After 14 days the snapshot is deleted and the only way is forward.

A decision to go back needs the workspace admin and Henrik. It does not need a meeting.

## After the move

The 4.2 control plane remains available for reading until January 31, 2027. Historical runs are copied to 5.0 with their metrics and parameters but without raw logs; if you need those, download them from 4.2 before that date.

Finally, delete pinned values that only protected you from old defaults. In a rehearsal with a copy of `infra`, 9 of 14 pinned parameters turned out to have no reason left.
