# Model council minutes, October 14, 2026

**Present:** Priya Raman (chair), Tomas Wilk, Callum Reyes, Lucia Ferrer, Diego Arriaga, Marcus Oller, Henrik Solberg
**Absent:** Beatrice Nolan (sent written comments)
**Minutes:** Rashid Omar

The minutes of September 9 were accepted with one correction: Lucia Ferrer had said "corrections," not "retraining," under item 3. The published version is already right.

## 1. Memory failures at Dorval Books

Callum Reyes gave a first account of the outages on October 6 and 7. The written review will follow next week. In short, longer inputs filled the GPU memory, and the gate in front of the model does not take the length of an input into account.

Tomas Wilk asked if the same could happen to other Plover customers. Callum Reyes answered that it could happen to anyone whose input limit is raised, and that no such change will be made before the gate has been rebuilt. Henrik Solberg added that replicas for new customers would come from the same pool of machines, so another failure could spread beyond one customer.

Marcus Oller defended the September decision. Vantis Parcel had planned training sessions for its agents, and the fault concerned a setting, not the model. Priya Raman replied that five days before the start we could not say how much traffic a replica can bear.

**Decision 2026-10-A.** Decision 2026-09-A is suspended. No new customer joins the Plover-13B preview until the council has seen a load test with token-based admission. Dorval Books keeps its access. In favor: 6. Against: 1 (Oller).

Marcus Oller will call Vantis Parcel and Ebro Parts today.

## 2. Year-end freeze, second reading

Lucia Ferrer and Marcus Oller had filed a request to reopen the matter. Their paper lists 14 releases from the past two holiday seasons. Nine of them corrected something that customers had complained about, and none caused an incident. Shopping patterns change in the last week of November, and a version prepared in October is out of date by then.

Tomas Wilk accepted the argument for November but not for the second half of December, when half of the reviewers are away.

**Decision 2026-10-B.** The freeze for Tier 1 and Tier 2 models starts on December 14, 2026 instead of November 23. The end date, January 4, 2027, is unchanged. In favor: 7.

The separate and earlier freeze of the Gannet endpoint, which the serving team keeps every year, is not affected.

Until the freeze begins, releases for retail customers need a rollback rehearsal in the same week.

## 3. Red team scope

Priya Raman has spoken with both companies. Neither offer includes attacks through uploaded documents, which was our actual problem in November 2025. Adding them costs $14,000 with either company.

**Decision 2026-10-C.** The budget for the external red team is raised from $48,000 to $62,000, and attacks through documents are part of the assignment. In favor: 6. Abstained: Henrik Solberg.

## 4. Late actions

| Ticket | Action | Previous date | Discussion | New date |
|---|---|---|---|---|
| MUR-5874 | Held-share alert per customer | September 30, 2026 | Data now available every five minutes; rule being tuned on August traffic | November 20, 2026 |
| MUR-5130 | Archive evaluation sets of retired models | September 15, 2026 | No owner after a transfer; low value | dropped |

Diego Arriaga apologized for the delay of the first one. In the meantime Nadia Brandt looks at the held share of each fraud customer by hand every morning. The council asked her to write down how long this takes, as an argument for finishing the alert.

For the second, the reason recorded is that the storage would cost more than the sets are worth, since the raw data remains available.

## 5. Heron-S progress

Sofia Lindqvist reported by message. The additional tickets have been labeled, and training started on October 12. She expects results in the last week of the month. No decision was needed.

Lucia Ferrer wondered whether the exception list on the customer page is read by anybody. Two customers have asked about it since September, both politely.

## 6. Written comments from Beatrice Nolan

- The data agreement with Ebro Parts was signed on October 2. Her abstention in September no longer has a reason, although the point is moot for now.
- Reminders for approvals that end this winter have gone out. Three owners have answered.
- She asks presenters to avoid customer names on slides that are later shared outside the council.

## 7. Other business

Henrik Solberg described the maintenance planned for Granite on November 7 and 8. Training jobs will be paused and serving moves to spare machines. Nobody objected.

The November meeting would fall on Veterans Day. It was moved by one day, to Thursday, November 12, 2026.
