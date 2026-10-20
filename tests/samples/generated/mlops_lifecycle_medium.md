# The MLOps Lifecycle: Running Models in Production

MLOps is the practice of keeping machine learning systems healthy after the first demo. Ordinary software changes when someone edits the code. A learning system also changes when the data changes, so it can fail on a day when nobody touched anything.

## The loop

The lifecycle is a loop rather than a line: define the goal, collect data, train, evaluate, deploy, monitor, and return to the start with what was learned. Each stage leaves something behind that the next one can check, such as a dataset version, a training report or an alert.

The goal comes first. "Predict churn" is not a goal; "contact 500 customers per week and keep at least 60 of them" is. A clear goal determines the metric, the acceptable latency and the budget, and it tells the team when to stop improving.

## Reproducible training

A result can be repeated only if four things are recorded: the code version, the data version, the configuration and the software environment. A random seed helps, although parallel hardware can still introduce tiny differences. A good test is to ask a colleague to rebuild last quarter's model from the records alone.

Training should run as a pipeline of small steps: validate the data, build features, train, evaluate, and register. When a step fails, only that step and its successors run again. Notebooks are excellent for exploring, but a notebook executed by hand at midnight is not a pipeline.

## One place for approved models

A model registry stores trained models with their version, metrics, data reference, owner and stage. The serving system asks the registry for the approved version instead of loading a file someone copied to a server. Rolling back then means pointing to the previous version, which takes minutes rather than a new training run.

Promotion should require evidence. A simple gate demands that the candidate beat the current model on a fixed test set, stay within the latency limit and show no important loss on any key customer segment.

## Watching the inputs

The term data drift describes a change in the distribution of the inputs compared with a reference period. New phone models appear, prices rise, a partner starts sending dates in another format. The model has not changed, but its questions have.

Labels often arrive weeks late, so input checks are the earliest warning available. Watch missing values, unseen categories and the range of each numeric field. Not every shift is harmful, and not every harmful change is visible in the inputs, so treat an alert as a reason to investigate and not as an automatic order to retrain.

## Starting small

A small team does not need ten tools. A repository, a scheduled job, a table of model versions, a dashboard with five charts and a written rollback procedure are enough for the first system. Add a platform when several models share the same pain.

## Releasing with care

Offline tests cannot reveal everything, so exposure should grow in steps. In shadow mode, the new model receives real traffic but its answers are only logged. In a canary release, a small share of users gets the new version. With 20,000 daily requests and a 5 percent share, about 1,000 requests a day exercise the candidate. If error rate or latency crosses an agreed limit, traffic returns to the old version automatically.

Blue-green deployment keeps two complete environments and switches all traffic at once. The switch back is fast, but running both environments costs more while they overlap. An A/B test has a different purpose: it measures whether the new version improves the business result, so it needs random assignment and enough time.

## The gap between two code paths

One of the most frequent causes of disappointing launches is training-serving skew, where the features computed online differ from those used in training. The cause may be two implementations of one formula, a stale cache or a time zone. The symptom is a good offline score followed by weak live results from the first day.

A direct test is to log the features of a few hundred live requests, recompute them with the training pipeline and count mismatches. Drift, by contrast, usually grows over time and appears even when both paths agree.

## Measuring drift

The population stability index compares two binned distributions by adding (new - old) × ln(new / old) over the bins. If a feature moves from 50 and 50 percent to 60 and 40 percent, the index is about 0.04. A common rule of thumb treats values under 0.1 as stable, values from 0.1 to 0.25 as worth a look, and larger values as a major shift. These limits are conventions, and large samples need judgment because even trivial differences become detectable.

Text and images have no natural bins. One practical check is to average the embeddings of each week and compute the cosine similarity between that average and the reference average. In an illustrative service, a fall from 0.98 to 0.91 after a product launch showed that users had begun to ask about something new. The alarm threshold should come from the variation observed in normal weeks.

## Deciding when to retrain

Three triggers are common: a calendar, a drop in quality and a change in the data. A calendar is simple and predictable but may retrain without need. A quality trigger is the most relevant, yet it depends on labels. A data trigger reacts early, with some false alarms.

Retraining on corrupted data only makes the problem permanent. The pipeline should validate the new data first, train a candidate, compare it with the current model and keep the old one if the candidate is not better.

## Service objectives

A prediction service needs explicit targets. Availability of 99.9 percent over a 30-day month allows 43.2 minutes of downtime. Latency should be described with percentiles: an average of 80 milliseconds can hide a 95th percentile of 900, which is what one request in twenty experiences or exceeds.

Always define a fallback. If the model does not answer in time, return a cached value, a rule or a clear message. A modest answer that arrives is usually better than an error page.

## Stage summary

| Stage | Output | Check before moving on |
|-------|--------|------------------------|
| Data | Versioned dataset | Schema and range tests pass |
| Training | Candidate model | Run can be reproduced |
| Evaluation | Report per segment | Beats the current model |
| Deployment | Registered version | Rollback has been rehearsed |
| Monitoring | Dashboard and alerts | Each alert has an owner |

## Drift reference

| Index value | Reading | Usual response |
|-------------|---------|----------------|
| Under 0.1 | Stable | None |
| 0.1 to 0.25 | Moderate shift | Inspect the feature |
| Over 0.25 | Major shift | Investigate and consider retraining |
