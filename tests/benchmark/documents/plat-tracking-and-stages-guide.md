# Experiment Tracking and Registry Stages

For Murmur 5.0. Published August 11, 2026. Owner: Aiko Tanabe. Reviewed by Beatrice Nolan and Priya Raman.

A run records what you did. A model version is what came out and might be used. This guide covers both, and the path from one to the other.

## Runs

Start a run with `murmur.start_run(name=..., project=...)`. Some things are recorded without asking: the commit, the container image, the GPU type, the configuration in effect and the versions of the datasets read through the client. Datasets opened by path are not recorded. Please do not open them by path.

What you have to record yourself: parameters, metrics and the reason for the run. The `note` field is required for runs longer than 1 hour. "test" is not a note.

### Limits

| Item | Limit |
|---|---|
| Metrics per run | 2,000 distinct names |
| Points per metric | 100,000; beyond this they are thinned |
| Parameters per run | 500 |
| Tags per run | 50 |
| Single logged file | 2 GB |
| Runs under one parent | 1,000 |

Metrics are uploaded every 10 seconds. A run that sends nothing for 30 minutes is marked as stalled, and after 6 hours it is closed. A closed run can be reopened for 48 hours.

### How long things are kept

Metrics and parameters are kept forever. Raw logs are deleted after 60 days. Files logged to a run are deleted after 120 days, unless the run produced a registered version or has the tag `keep`. Intermediate checkpoints follow their own rule: the newest five per run, and none 30 days after the run ends.

If you will need something for a paper or an audit, tag it `keep` on the day. People remember on day 121.

### Conventions

- Run names: `<model>-<purpose>-<date>`, for example `tern2-holiday-20261012`.
- One project per model. Side studies go in the project `<model>-lab`.
- Use a parent run for sweeps, with the search space in the parent.
- Mark the run that others should compare with as `baseline`. A project can have only one, and moving the tag is logged.

## Registering a version

`murmur model register --run <id> --model <name>` creates a version in Draft. The version keeps a permanent link to its run. The run must be closed, its code must be committed, and the working tree must have been clean when it started. A dirty tree can be registered with `--allow-dirty`, but such a version can never leave Draft.

Version numbers have two parts, major and minor. Use a new major number when the input or output changes in a way that callers will notice. Otherwise raise the minor one.

## The four stages

**Draft.** Anything goes. Drafts are visible only within the workspace and are deleted after 90 days without activity.

**Candidate.** The version is proposed for production. To get here it needs a model card, an input and output signature, and an evaluation run linked to it. Candidates are visible to the entire company. A model can have up to 3 at once.

**Live.** The version receives production traffic. Exactly one per endpoint. During a rollout, the new version is still a Candidate; it becomes Live when it reaches 100 percent of traffic, and the previous version is Retired at that moment. It stays warm for another 72 hours.

**Retired.** No traffic. The artifact is kept for 270 days and then deleted, but the record, the card and the link to the run remain. A version under legal hold is not deleted; Beatrice Nolan sets and lifts holds.

## Moving between stages

| From | To | Who requests | Approvals needed |
|---|---|---|---|
| Draft | Candidate | Experimenter | none, automatic checks only |
| Candidate | Live | Deployer | 1 Approver from the workspace; plus 1 Responsible AI Reviewer if the card says `risk: high` |
| Live | Retired | Deployer, or automatic | none |
| Candidate | Draft | anyone in the workspace | none |
| Retired | Candidate | Approver | 1 platform admin |

The person who registered the version cannot be its Approver. An approval in the registry only records, for the software, a decision that was made under the model release policy. It does not replace that decision, and the policy has its own approvers and periods. A change to the model card cancels the registry approvals, and they must be given again.

Stages cannot be skipped. Draft to Live fails, whoever asks.

Bringing back a Retired version is meant for emergencies, when both the current and the previous version are bad. It works only while the artifact exists.

## What the automatic checks look for

1. The card has all required sections and names an owner who still works here.
2. The signature matches a sample of 100 recorded requests.
3. The evaluation run used a dataset version published in the past 12 months.
4. The artifact loads in the standard serving image in less than 10 minutes.
5. No dependency has a known critical vulnerability.

A failed check gives the reason, and you can run them ahead of time with `murmur model check`. Checks take about 15 minutes, most of it loading. Nobody can waive the first two. The others can be waived by an Approver, with a written reason that stays on the version page.

## Comparing versions

`murmur model compare <name> 2.2 2.3` puts metrics, parameters, dataset versions and dependencies side by side. It refuses to compare metrics computed on different dataset versions unless you add `--force`, and then it prints a warning on each line. That warning has a way of ending up cropped out of slides. Leave it in.
