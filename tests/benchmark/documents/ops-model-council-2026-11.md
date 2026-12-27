# Model council minutes, November 12, 2026

**Present:** Priya Raman (chair), Tomas Wilk, Callum Reyes, Lucia Ferrer, Marcus Oller, Henrik Solberg, Beatrice Nolan
**Absent:** Diego Arriaga (represented by Nadia Brandt, without a vote)
**Minutes:** Rashid Omar

The minutes of October 14 were accepted without changes.

## 1. Renewals

Two Tier 1 approvals end before the next meeting and had been prepared in time.

- **Gannet 5.1.** Nadia Brandt presented the new evaluation and the fairness report. All slices are within limits; new accounts have the status "watch." Renewed from today. In favor: 7.
- **Plover-7B 1.6.** Marcus Oller presented. The hostile document tests let 9 of 300 through, exactly at the limit. Renewed from today. In favor: 7.

The renewal of Plover-13B 1.3 was handled in the same session after item 2, also with 7 votes in favor. Remaining renewals do not need the council and are up to the owners. Beatrice Nolan has the list.

## 2. Plover-13B preview, continued

Callum Reyes showed the load test the council had asked for. With admission by tokens, a replica stayed up for six hours at the maximum input length, and excess requests waited in line. Waiting time at the peak was unpleasant, up to 40 seconds, but nothing crashed.

Marcus Oller asked for both customers to start. Henrik Solberg said that after the maintenance weekend he has spare machines for one more customer this year, not for two. Vantis Parcel has the earlier request and the trained agents. Ebro Parts said on the phone that it can wait.

Priya Raman wanted a limit on the number of users, so that we learn something before we are surprised.

**Decision 2026-11-A.** Decision 2026-10-A is lifted in part. Vantis Parcel may join the Plover-13B preview from December 7, 2026, with at most 40 named users. Ebro Parts does not join for now; the council will look at its request again in February 2027. In favor: 6. Abstained: Oller.

No date for the end of the preview was discussed.

## 3. Heron-S exception

The candidate version arrived on October 29, one day before the milestone. Its gap in macro recall is 0.058. That is better than 0.071 and still above the limit.

Sofia Lindqvist asked for four more weeks. Tomas Wilk was inclined to agree, since the progress is real. Priya Raman was not. The September decision says "below the limit," the standard says that a missed milestone ends the exception, and an exception that bends the first time it is tested is worth nothing. Beatrice Nolan supported her. The discussion was friendly and lasted forty minutes.

**Decision 2026-11-B.** Exception FX-2026-03 is withdrawn with effect from November 30, 2026. From that date, tickets that Heron-S 3.2 classifies with a confidence below 0.70 go to a person. The team may continue to work on the candidate and submit it as a normal release. In favor: 4. Against: 2 (Wilk, Oller). Abstained: Ferrer.

Grace Whitlow will inform the customers that use Heron-S. The new minimum also applies to customers who have set a lower threshold of their own. The expected extra load for customers with a lower threshold is about 6% of their tickets.

## 4. Year-end freeze, end date

Three retail customers count their stock in the first full week of January and asked us not to change anything while they do. Lucia Ferrer, who had argued for a shorter freeze in October, supported the request, because a new forecast during a stock count cannot be evaluated anyway.

**Decision 2026-11-C.** The freeze for Tier 1 and Tier 2 models ends on January 11, 2027 instead of January 4. The start date of December 14, 2026 stays as decided in October. In favor: 7.

## 5. Open actions

| Ticket | From | State |
|---|---|---|
| MUR-6344 | IR-2026-10 | finished; shown under item 2 |
| MUR-6347 | IR-2026-10 | finished |
| MUR-6348 | IR-2026-10 | on schedule |
| MUR-5874 | IR-2026-07 | in test with two customers; date of November 20 confirmed |

Nadia Brandt reported that the daily check by hand takes 25 minutes and has found one real problem since October, at a customer whose own staff had changed a setting.

## 6. Red team

The company has been chosen and the contract signed within the approved budget. Work starts on January 18, 2027. Priya Raman will present results in February. Teams are asked not to fix things quietly in the week before.

## 7. Other business

- Henrik Solberg confirmed that the maintenance on Granite went as planned, apart from one switch that had to be replaced.
- Lucia Ferrer proposed that the council publish a one-page summary of its decisions for all staff, since people quote old decisions that were changed later. Rashid Omar will write a first one in December.
- Tomas Wilk thanked everyone for keeping the meeting under two hours. It took one hour and fifty-five minutes.

The next meeting takes place on Wednesday, December 9, 2026.
