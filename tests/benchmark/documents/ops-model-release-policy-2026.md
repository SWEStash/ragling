# Model review and release policy, version 2.0

Document MRP-01. In force since March 2, 2026. Status: current. Supersedes version 1.4.
Owner: Priya Raman, responsible AI. Approved by Ines Falk and Tomas Wilk. Next revision: March 2027.

## 1. Purpose and scope

This policy governs how a model version reaches customers at Quillmere and how long it may stay there. It covers models trained by us, models adapted from public weights and models bought from vendors. It also covers changes that alter a model's effect without altering the model: decision thresholds, prompts and retrieval settings (section 6).

## 2. Risk tiers

The model council assigns the tier when a model is registered and confirms it at every renewal.

| Tier | Description | Current models |
|---|---|---|
| 1 | Acts on money or individuals without a person in between, or generates text for people outside Quillmere | Gannet, Plover-7B, Plover-13B |
| 2 | Shapes a customer's operations; errors can be corrected within a day | Tern-1, Tern-2, Heron-S, Heron-L |
| 3 | Input to another system | Sandpiper |
| 4 | Internal use only, no customer data | tools and experiments |

A preview does not lower the tier. A model offered to one customer under a preview agreement needs the same evidence as any other.

## 3. Evidence

| Evidence | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---|---|---|---|---|
| Model card | yes | yes | yes | short form |
| Evaluation, at most this old | 45 days | 60 days | 90 days | none |
| Fairness report | yes | yes | no | no |
| Leakage and skew checks | yes | yes | yes | no |
| Hostile input tests | yes | generative only | no | no |
| Shadow report | yes | yes | yes | no |
| Harm statement | yes | no | no | no |

If the main metric improves by more than five points over the version in service, a second reader outside the owning team must explain the gain before the request goes to the approvers.

## 4. Approvers

- **Tier 1:** the model council, by majority, with the head of responsible AI among those in favor.
- **Tier 2:** the head of responsible AI and the lead of the owning team.
- **Tier 3:** the lead of the owning team and the serving lead.
- **Tier 4:** the owner alone.

Nobody approves a version they trained. The council meets monthly; between meetings it can decide by written vote if at least four members take part.

## 5. Shadow period

| Tier | Shadow period | Time to stay at or below 10% of traffic |
|---|---|---|
| 1 | 15 business days | 3 business days |
| 2 | 7 business days | 1 business day |
| 3 | 2 business days | owner decides |
| 4 | none | owner decides |

Shadow runs must use live traffic and the features or passages produced by the serving path. Replays are accepted as additional evidence only.

## 6. Changes that are not new versions

A change of decision threshold needs the approval of the owning lead when it moves the threshold by 5% of the score range or less, and is treated as a new version when it moves it further. Prompt changes for Tier 1 models need the hostile input tests and one approver from responsible AI, without a shadow period.

Moving a model to another platform version is not a release. The owner nevertheless confirms in writing that the configuration of every customer is the same before and after.

## 7. Validity of approvals

Approvals run from the day they are given.

| Tier | Valid for |
|---|---|
| 1 | 6 months |
| 2 | 9 months |
| 3 | 12 months |
| 4 | 18 months |

There is no grace period. A model whose approval has expired is served only with a written extension from the head of responsible AI, for at most 14 days.

Transitional rule: an approval given under version 1.4 keeps the validity it was given, but ends on December 31, 2026 at the latest.

## 8. Emergency releases

During an open SEV-1 or SEV-2 incident, the head of responsible AI and the VP engineering may jointly authorize a release without a shadow period. The complete request must be filed within 48 hours, weekends included. The next council meeting reviews every emergency release, whether it went well or not.

## 9. Exceptions

An exception covers one requirement and one version. The council grants it for up to 30 days and may renew it once. Fairness limits have their own procedure, described in the fairness and bias testing standard.

## 10. Records

The registry keeps requests, evidence, votes and dissenting opinions for five years after a version leaves service. Shadow outputs are deleted after 90 days unless an incident review needs them.

## 11. Notes for model owners

- Start the renewal of a Tier 1 approval about eight weeks before it ends. The shadow period does not apply to renewals, but the evaluation must be new, and the council meets only once a month.
- A rollback to a version with a valid approval is always allowed. To a version with an expired one it is allowed for 72 hours.
- Releases are possible from Monday to Thursday until 14:00 Mountain Time, outside any freeze announced by the council.
- If a customer asks to skip the shadow period, the answer is no. Customers may ask for a longer one.
