# Model review and release policy, version 1.4

Document MRP-01. In force from February 5, 2024 to March 1, 2026. Status: superseded.
Owner: Priya Raman, responsible AI. Approved by Tomas Wilk.

## 1. Purpose

Quillmere's models decide which payments are held, how much stock is ordered and who answers a support ticket. This policy sets out what must be shown, and who must agree, before a model version serves a customer. It applies to every new model, every new version of an existing model and every return of a retired version to service. Prototypes that never see customer traffic are outside its scope.

## 2. Risk tiers

Each model has one tier, assigned by the head of responsible AI when it is registered and reviewed once a year.

| Tier | Description | Examples |
|---|---|---|
| 1 | Acts on money or on individuals without a person in between | Gannet |
| 2 | Shapes operations; a person can correct the result in time | Tern-1, Heron-S, Heron-L |
| 3 | Internal use, or an input to another system | Sandpiper |

A generative model is placed in Tier 1 when it is first registered. It can be moved after six months of service.

If a model fits two descriptions, the lower number wins. A customer may ask for a stricter tier in its contract, never for a looser one.

## 3. Evidence

The model owner attaches the following to the release request.

- **All tiers:** model card, evaluation on the current test set, comparison with the version in service, rollback instructions.
- **Tiers 1 and 2:** results per customer for the five largest customers, and a shadow report.
- **Tier 1 only:** a bias assessment and a written statement of the harm expected from the worst plausible error.

An evaluation may be at most 90 days old on the day of the request. Results from a different dataset version do not count.

## 4. Approvers

| Tier | Approvers | Target for a decision |
|---|---|---|
| 1 | VP engineering and head of responsible AI | 5 business days |
| 2 | Lead of the owning team and one lead from another team | 3 business days |
| 3 | Lead of the owning team | 1 business day |

An approver who worked on the version must name a substitute. Silence is not approval, at any tier.

## 5. Shadow period

Before release, a new version runs beside the one in service and its results are recorded but not used.

- Tier 1: 10 business days
- Tier 2: 5 business days
- Tier 3: no shadow period

The period starts again if the version changes. It may be served on a replay of recorded traffic if live shadowing would exceed the available capacity; the report must say so.

## 6. Rollout

Tier 1 versions start at 10% of traffic for two business days. For the other tiers the owner decides. Releases take place from Monday to Thursday, before 15:00 Mountain Time.

## 7. Validity of approvals

An approval is valid for a limited time, counted from the day it is given:

- Tier 1: 12 months
- Tier 2: 18 months
- Tier 3: 24 months

When it expires the model may stay in service for 30 days while a renewal is under review. A renewal needs a fresh evaluation but no new shadow period.

An approval lapses early if the training data of the version is found to be unlawful or materially wrong.

## 8. Emergency releases

If a fault in service causes harm and a rollback is impossible, the VP engineering alone may authorize a release without a shadow period. The full request must be filed within 5 business days. If it is not, the version is withdrawn.

Going back to a version whose approval is still valid is not a release and needs no permission.

## 9. Records

Requests, evidence and decisions are kept in the model registry for three years after the version leaves service. Verbal approvals given in a meeting must be entered the same day by the person who asked for them.

## 10. Exceptions

The head of responsible AI may waive a single requirement for a single version, in writing, with a reason and an end date no more than 60 days away. A waiver cannot remove an approver. Waivers are reported to Tomas Wilk at the end of each quarter.

## 11. Common questions

**Does a new decision threshold count as a new version?** No. Thresholds belong to the customer configuration, and the lead of the owning team may change them. Please record the change.

**Does retraining on newer data with the same code count?** Yes, always, even if the metrics are identical to two decimal places.

**Can one request cover several customers?** Yes, if the version is the same for all of them. A version adapted to one customer needs its own request.

**What about models bought from a vendor?** Treat them like our own. If the vendor does not provide a model card, the owning team writes one from what it can observe.
