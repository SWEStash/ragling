# Roles and Permissions Reference (Murmur 5.0)

Effective July 14, 2026. Last reviewed October 6, 2026. Owner: Aiko Tanabe; access policy: Beatrice Nolan.

Permissions in Murmur come from roles, and roles are given per workspace. Being an Approver in `fraud` gives you nothing in `forecast`. A person may hold several roles in one workspace.

## Roles for people

There are six.

| Role | Purpose | Given by | Expires |
|---|---|---|---|
| Viewer | Read runs, metrics, models and dashboards | workspace admin | never |
| Experimenter | Run jobs, log runs, register versions | workspace admin | never |
| Deployer | Create endpoints, start rollouts, roll back | workspace admin, after the serving course | after 12 months |
| Approver | Approve a version for production | workspace admin with the team lead's agreement | after 6 months |
| Responsible AI Reviewer | Second approval for versions marked `risk: high` | Priya Raman only | after 12 months |
| Workspace Admin | Members, quotas, settings, locks | platform admin | after 12 months |

Above these there is the platform admin, which is not a workspace role. Three people have it: Henrik Solberg, Aiko Tanabe and one rotating member of the infrastructure team. Platform admin access is taken for a session of 2 hours with a written reason, never held permanently.

An expiring role sends a reminder 21 days before the end. If nobody renews it, it lapses quietly at midnight Mountain Time.

## Permission matrix

| Action | Viewer | Experimenter | Deployer | Approver | Workspace Admin |
|---|---|---|---|---|---|
| Read runs and metrics | yes | yes | yes | yes | yes |
| Download model artifacts | no | yes | yes | yes | yes |
| Submit jobs | no | yes | no | no | yes |
| Submit `urgent` jobs | no | no | no | no | yes |
| Register a version | no | yes | no | no | yes |
| Create or delete endpoints | no | no | yes | no | yes |
| Start a rollout | no | no | yes | no | no |
| Roll back | no | no | yes | yes | yes |
| Approve for production | no | no | no | yes | no |
| Create feature views | no | yes | no | no | yes |
| Start a backfill longer than 90 days | no | no | no | no | yes |
| Add or remove members | no | no | no | no | yes |
| Read the audit log | no | no | no | no | yes |
| Delete runs | no | own only, 7 days | no | no | yes |

Roles add up; they do not contain each other. A Deployer who also wants to train models needs Experimenter as well. This surprises people coming from other tools, and it is intentional: we want to see who can ship.

A Workspace Admin cannot approve a version or start a rollout without holding those roles too. An admin can give them to somebody, including themselves, but the change is sent to Beatrice Nolan the same day.

The Responsible AI Reviewer can read everything in every workspace and can give the second approval. Nothing else.

## Separation of duties

- Nobody approves a version that they registered.
- For one version, the person who starts the rollout and the Approver must be different people.
- Responsible AI Reviewers may not belong to the team that built the model.

The system enforces all three. A small team that cannot satisfy them should ask for an Approver from a neighboring team, for one version at a time.

## Service accounts

Service accounts belong to a workspace and have a human owner. When the owner leaves the company, the account is suspended after 14 days unless somebody takes it over.

| Account role | May do | May not do |
|---|---|---|
| `svc-train` | Submit jobs at `standard` or `spot`, log runs, register versions | Touch endpoints |
| `svc-serve` | Call endpoints, read online features | Read the registry |
| `svc-deploy` | Start rollouts that are fully approved, roll back | Approve, register versions |
| `svc-read` | Read runs, metrics and the registry | Write anything |

An account has exactly one role. If a pipeline trains and deploys, it needs two accounts. A workspace may have up to 25 of them.

## Asking for access

1. Open a request in the access portal and name the workspace, the role and the reason.
2. The workspace admin answers within 2 business days.
3. The new role works at the next login. An open session keeps its old permissions.

Temporary access can be requested for 1 to 30 days and is approved in the same way. For on-call, use the `oncall` group: its members have Deployer in all workspaces, but only during their shift.

Contractors can be Viewer or Experimenter, for at most 90 days at a time, and never in `fraud`.

## Reviews and leaving

Workspace admins confirm the list of members every quarter. Whoever is not confirmed within 10 business days drops to Viewer. When people change teams, their roles in the old workspace end after 30 days, which leaves time to hand things over. When they leave the company, access ends the same day.

## When something is refused

Error MU-1004 means that you are known but not allowed. `murmur auth whoami` prints your roles in the current workspace. In our experience, half of these errors come from being in the wrong workspace, and the rest from a role that lapsed.
