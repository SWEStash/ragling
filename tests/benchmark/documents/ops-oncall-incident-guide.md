# On-call and incident response guide for model owners

Version 3.1, in force since September 1, 2026. Maintained by Callum Reyes and Henrik Solberg. Applies to all teams with a model in service.

## Who is on call

Each model family has a primary and a secondary. A shift lasts one week and changes on Tuesday at 10:00 Mountain Time, never on a Monday, when most weekly reports arrive. Nobody is primary for two weeks in a row. New team members shadow two shifts before they take one.

The primary must be able to reach a laptop within 15 minutes. Swaps are fine if they are in the schedule before the shift begins.

## Severity

Judge by the effect on the customer, not by how interesting the cause is. If two people disagree, use the higher severity and lower it later.

| Severity | Meaning | Examples |
|---|---|---|
| SEV-1 | Customers or their shoppers are being harmed now, and it is growing | legitimate orders held in bulk; assistant repeats planted instructions |
| SEV-2 | Service unusable for one customer, or wrong results with a financial effect | repeated crashes; forecasts wrong for a region |
| SEV-3 | Quality clearly reduced, with a workaround | search misses part of a catalog |
| SEV-4 | Internal only, or cosmetic | dashboard missing; late report |

## Response times

| | SEV-1 | SEV-2 | SEV-3 | SEV-4 |
|---|---|---|---|---|
| Acknowledge | 10 minutes | 20 minutes | 4 business hours | 2 business days |
| First message to the customer | 45 minutes | 2 hours | 1 business day | none |
| Further messages | every hour | every 4 hours | on change | none |
| Draft of the review | 3 business days | 5 business days | 10 business days | no review |
| Review published | 10 business days | 15 business days | 20 business days | no review |

Times count from the page, or from the customer's first contact if that came earlier. SEV-1 and SEV-2 apply day and night, weekends included.

## Escalation

1. The primary is paged by phone and app.
2. After 10 minutes without an answer the secondary is paged automatically.
3. After 20 minutes the lead of the owning team is paged.
4. After 45 minutes the VP engineering is paged. This has happened twice, and both times the cause was a wrong phone number. Check yours.

You can skip steps at any time. Nobody has ever been criticized for waking up a colleague, and we would like to keep it that way.

A SEV-1 needs an incident commander who does not debug. By default this is the secondary. The commander keeps the timeline, speaks to the account team and decides on rollback. If the owning lead and the commander disagree about a rollback, the rollback happens.

Call Priya Raman's team for any SEV-1 on a generative model, and for any incident in which a group of people may have been treated unfairly. Call Beatrice Nolan's team if data may have reached the wrong place.

## The first thirty minutes

- Look at what changed in the last 24 hours. The page contains the list.
- Print the active configuration for the affected customer and compare it with yesterday's.
- Compare a handful of logged inputs with what you would expect. Look for nulls and zeros.
- Check one customer at a time. Totals over all customers have hidden several of our incidents.
- If the last release is less than 72 hours old and you have no better idea, roll back first and investigate afterwards.

Do not restart a service twice without saving memory and GPU statistics from the first failure.

## Paging rules

A page is for something a person must do now. Everything else is a ticket.

- Every paging alert links to a runbook. An alert without one is disabled after 14 days.
- An alert that fires three times in a week without leading to any action is turned into a ticket by the primary, who does not need permission.
- Quality alerts, such as drift or bias, page only between 07:00 and 20:00 unless the model acts on payments.
- More than eight pages in one shift is reported to the team lead, and the next planning meeting discusses it before anything else.
- Deployments may silence alerts for 30 minutes at most.

If you were paged between 23:00 and 05:00, start later the next day. You do not have to ask.

## Closing an incident

Say "stable" when the symptom is gone and "solved" when the cause has been demonstrated, for example by reproducing the fault and showing that the change removes it. The commander closes the incident. For SEV-1 this needs 24 hours without a recurrence.

## Reviews

Reviews describe systems and decisions. They name people as owners of actions, not as causes. Each has a timeline, an impact in numbers, one root cause, contributing factors and at most six actions, every one with an owner and a date.

An action that is 30 days late goes to the model council, which either sets a new date or drops it. Dropping an action is acceptable if the reason is written down. Letting it age is not.

Incident numbers are assigned when a review is opened and contain the year and a running number. Not every incident gets a number, and gaps in the sequence are normal.
