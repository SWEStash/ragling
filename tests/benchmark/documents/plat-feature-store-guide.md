# Feature Store Guide

Murmur 5.0. Published August 4, 2026; last edited October 13, 2026. Owner: Aiko Tanabe, with examples from the forecasting and fraud teams.

The feature store keeps two copies of every feature. The offline copy holds full history and feeds training. The online copy holds the latest value per entity and feeds endpoints. Both are written by the same job, and that is the whole point: a feature computed twice will be computed in two ways.

## Vocabulary

- **Entity**: what a feature describes, such as a store, a parcel or a card.
- **Feature view**: a group of features with one entity, one schedule and one owner.
- **Event time** (`event_ts`): when the thing happened.
- **Created time** (`created_ts`): when we learned about it.

## Point-in-time joins

To build a training set, give the store a table of entities and timestamps. For each row it finds the newest feature value that was known at that moment.

"Known" is the important word. A value qualifies only if both its event time and its created time are at or before the timestamp of the row. Many homemade joins look only at the event time. They then use a correction that arrived two days later, and the offline score is one you will never see in production.

```python
training = store.point_in_time_join(
    rows=labels,
    event_ts="decided_at",
    views=["card_activity_1h", "merchant_risk_daily"],
    tolerance_h=24,
)
```

The tolerance says how far back the search may go. It is 24 hours by default. If no value is found, the feature is null and the join report counts it under MU-2104. More than 5 percent nulls in one view fails the join, unless you pass `allow_nulls=True`.

Timestamps without a time zone are read as UTC. Denver-based tables have been bitten by this twice.

## Freshness and time to live

People mix these up, so slowly:

- **Freshness** asks whether the pipeline is late. When a view is older than its limit, the owner is alerted. Callers still get the value, with a warning.
- **Time to live** asks whether the value is too old to use at all. After that, callers get an error, MU-2103, or null if the view sets `on_expired: null`.

The platform defaults are 60 minutes for the freshness limit and 24 hours for the time to live. Views can set their own, and most of the important ones do:

| Feature view | Workspace | Schedule | Freshness limit | Time to live | On expired |
|---|---|---|---|---|---|
| `card_activity_1h` | fraud | every 5 min | 15 min | 2 h | error |
| `merchant_risk_daily` | fraud | daily, 02:00 MT | 26 h | 72 h | null |
| `store_sales_daily` | forecast | daily, 04:30 MT | 28 h | 96 h | error |
| `promo_calendar` | forecast | weekly, Mondays | 170 h | 168 h | null |
| `depot_load_hourly` | forecast | hourly | 90 min | 6 h | null |
| `requester_history` | lang | every 30 min | 60 min | 24 h | null |

Yes, `promo_calendar` expires before it alerts. The time to live is at its maximum and the freshness limit allows for a late Monday file. The forecasting team knows, and the model treats a missing promotion as no promotion.

Choose the limits from the use, not the schedule. A good start is a freshness limit of three times the interval for frequent views, and a time to live of the longest outage you would be comfortable sleeping through.

## Writing a feature view

1. Write the transformation as a function in the team's repository. No notebooks.
2. Declare entity, schedule, owner and limits in `feature_view.yaml`.
3. Run `murmur features test`. It executes the function on a sample of 10,000 rows and checks types and nulls.
4. Open a pull request. A reviewer from another team is required if the view will be shared between workspaces.
5. After the merge, the view starts in shadow mode for 48 hours: it is computed but cannot be read by endpoints.

A view name cannot be reused after deletion for 30 days.

## Backfills

A backfill computes history for a new or changed view. `murmur features backfill card_activity_1h --from 2026-01-01 --to 2026-06-30` splits the range into daily partitions and processes 16 at a time by default.

Rules worth knowing before the first one:

- One request covers at most 400 days. For more, submit consecutive ranges.
- Two backfills of one view may not overlap in time. The second is refused with MU-2106.
- Backfills write only to the offline copy. Add `--online` to refresh the latest values too; few people need it.
- Rows written by a backfill have `created_ts` set to the event time plus the normal delay of the pipeline, not to the moment of the backfill. Otherwise no point-in-time join would ever find them.
- Ranges above 90 days run only between 20:00 and 06:00 Mountain Time.
- A changed transformation needs a new view version. A backfill never overwrites the values of an existing version.

If a partition fails, the rest continue. `--retry-failed` picks up only those that are missing.

## Costs and cleaning up

Online storage is charged to the workspace. Views that no endpoint has read for 60 days are listed on the first of each month, and the owner has 14 days to object before the online copy is dropped. The offline copy is kept.

## Where things go wrong

The three classic mistakes: joining on the event time only, setting a very long tolerance to get rid of nulls, and testing with `--online` against production. The last one has a confirmation prompt since October.
