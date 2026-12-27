# Model council minutes, September 9, 2026

**Present:** Priya Raman (chair), Tomas Wilk, Callum Reyes, Lucia Ferrer, Diego Arriaga, Marcus Oller, Beatrice Nolan
**Absent:** Henrik Solberg
**Minutes:** Rashid Omar
**Place:** Denver, large meeting room, and video

## 1. Approval register

Beatrice Nolan presented the register, which had been checked line by line over the summer. Dates of approval, as recorded:

| Model version | Approved on | Under policy version |
|---|---|---|
| Heron-S 3.2 | August 12, 2025 | 1.4 |
| Heron-L 2.4 | November 4, 2025 | 1.4 |
| Plover-7B 1.6 | December 4, 2025 | 1.4 |
| Sandpiper 2.1 | February 12, 2026 | 1.4 |
| Tern-2 2.3 | April 9, 2026 | 2.0 |
| Plover-13B 1.3 | May 14, 2026 | 2.0 |
| Gannet 5.1 | June 8, 2026 | 2.0 |

The register does not show end dates. Diego Arriaga asked for a column. Beatrice Nolan prefers to calculate them from the policy so that they cannot disagree with it. She will send reminders to owners.

## 2. Plover-13B preview

Marcus Oller asked to open the limited preview to two more customers. Dorval Books has used it since the summer and is content. Vantis Parcel and Ebro Parts have both asked.

Callum Reyes noted that each new customer needs its own replicas on Granite, and that he can provide them by the middle of October. Priya Raman asked whether the hostile document tests had been repeated on the current version. They had, with 5 of 300 succeeding, below the limit.

**Decision 2026-09-A.** Vantis Parcel and Ebro Parts may join the Plover-13B preview from October 19, 2026. In favor: 6. Against: 0. Abstained: Beatrice Nolan, because the data agreement with Ebro Parts was not signed.

## 3. Year-end freeze

Tomas Wilk proposed a release freeze over the holiday season, as in earlier years. Retail customers want no surprises between Thanksgiving and the first week of January.

Lucia Ferrer objected that forecasting would be locked out in the very weeks when corrections matter most. Tomas Wilk replied that incidents have the emergency procedure. The discussion was long and not everybody was convinced.

**Decision 2026-09-B.** No releases of Tier 1 and Tier 2 models from November 23, 2026 to January 4, 2027. Rollbacks and emergency releases remain possible. In favor: 5. Against: 2 (Ferrer, Oller).

## 4. Fairness exception for Heron-S

The renewal tests for Heron-S 3.2 found a gap in macro recall of 0.071 between tickets by native and by non-native English speakers. Sofia Lindqvist, guest for this item, explained that short tickets with unusual word order are the main source. The team plans to add 60,000 such tickets to training and expects a candidate version in the fall.

Priya Raman reminded the council that the exception ends early if a milestone is missed, and asked for a date the team actually believes in. Sofia Lindqvist chose October 30.

**Decision 2026-09-C.** Exception FX-2026-03 is granted for Heron-S 3.2 until January 31, 2027. Milestone: a candidate version with a gap below the limit by October 30, 2026. Unanimous.

## 5. External red team

Priya Raman requested money for an outside team to attack the Plover models for three weeks in January. Two offers had been received. She will choose after reference calls and did not want to name the companies in the minutes.

**Decision 2026-09-D.** A budget of $48,000 is approved for the external red team. In favor: 7.

## 6. Open actions from incident reviews

Rashid Omar went through the list. All actions from IR-2026-04 are closed. From IR-2026-07, three of four are closed. The remaining one, MUR-5874, needs held-share data at a finer grain than the warehouse stores today. Diego Arriaga still hopes to meet the date of September 30.

One action from 2025 was found open: showing the uploader next to citations (MUR-4471) had been built and never switched on for one customer. Marcus Oller will take care of it this week.

## 7. Other business

- Lucia Ferrer reported that the last customer left Tern-1 before its retirement date and that nothing depends on it anymore.
- The council's written votes over the summer were read into the record. There were two, both about wording.
- Callum Reyes suggested starting at 09:00 rather than 08:30, for the benefit of those who bring children to school. Agreed without a vote.

The next meeting takes place on Wednesday, October 14, 2026.
