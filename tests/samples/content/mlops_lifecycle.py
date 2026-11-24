"""Sample content: operating machine learning systems (English, MD)."""

TOPIC = "mlops_lifecycle"
TITLE = "The MLOps Lifecycle: Running Models in Production"
LANGUAGE = "English"

METADATA = {
    "authors": ["Example Author Nine", "Example Author Ten"],
    "tags": ["mlops", "monitoring", "deployment"],
    "published_at": "2021-04-19",
}

BM25_ANCHOR_PHRASES = [
    "model registry",
    "training-serving skew",
    "data drift",
    "cosine similarity",
    "canary release",
]

SMALL = """MLOps is the practice of keeping machine learning systems healthy after the first demo. Ordinary software changes when someone edits the code. A learning system also changes when the data changes, so it can fail on a day when nobody touched anything.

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

A small team does not need ten tools. A repository, a scheduled job, a table of model versions, a dashboard with five charts and a written rollback procedure are enough for the first system. Add a platform when several models share the same pain."""

_MEDIUM_EXTRA = """## Releasing with care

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

Always define a fallback. If the model does not answer in time, return a cached value, a rule or a clear message. A modest answer that arrives is usually better than an error page."""

_LARGE_EXTRA = """## Continuous integration for models

Traditional tests check code, and learning systems need two further kinds. Data tests verify assumptions about the inputs: identifiers are unique, ages fall between 0 and 120, today's file has a row count within 20 percent of the usual one. Model tests verify behavior: a loan score must not improve when declared debt rises, and swapping a first name should not change the outcome.

Speed matters. A quick suite with a tiny dataset can run on every change in a few minutes, while the complete training job runs nightly. A model that trains successfully on 200 rows proves that the pipeline is connected, even though its accuracy is useless.

Continuous training extends the idea. The pipeline itself is the deployed product, and each run may generate a new model version. The approval gate becomes more important because no person examines every run.

## Capacity and cost

Average concurrency equals arrival rate multiplied by service time. A service that receives 200 requests per second and needs 0.05 seconds for each one has 10 requests in progress on average. Size the system for the peak and not for the average, and leave a margin for retries.

Batch prediction is often the cheapest design. If recommendations change once a day, compute them overnight and store them in a table. Real-time inference is justified only when the answer depends on something that happened seconds ago.

For services built on language models, cost follows tokens. Take 100,000 monthly requests with 1,500 tokens each: that is 150 million tokens, or 30 dollars at an illustrative price of 0.20 dollars per million. Shorter prompts, cached prefixes and a small model for simple requests can reduce the bill without visible loss. Put a budget alert on this figure, since a loop in a client can multiply it within hours.

## Observability in practice

Three layers of monitoring answer three questions. System metrics tell whether the service is running: errors, latency, memory. Data metrics tell whether the inputs look normal. Quality metrics tell whether the predictions are right. Teams commonly build the first layer and postpone the others, which is why silent failures last for months.

For each prediction, log a request identifier, the model version, the inputs or a reference to them, the output and the time. When the true outcome arrives, join it through the identifier. Without that link, live accuracy cannot be computed. Remove or mask personal data before storing logs, and set a retention period.

Alerts should lead to action. If nobody knows what to do when an alert fires, turn it into a dashboard chart or delete it. A written runbook with the first three checks shortens incidents more than an extra chart does.

## Feedback loops

A deployed model influences the data it will later learn from. A recommender shows ten items, users click on some of them, and those clicks become training data; items that were never shown cannot earn clicks. After several rounds the system may be confident about a narrow set and blind to the rest.

Reserve a small share of traffic, perhaps 1 percent, for exploration, and record why each item was shown. The random share provides cleaner data for training and evaluation. Its short-term cost is small and should be agreed with the product owner in advance.

## Governance and people

Every production model should have a short model card: purpose, training data, metrics per group, known limits and contact person. The card makes reviews faster and prevents reuse in contexts the model was not built for.

Roles need to be clear as well. Someone owns the data source, someone owns the model and someone answers the alert at night. In small teams these may be the same person, but the responsibility must be written down. An unowned model is a common source of technical debt, an issue described for learning systems in a well-known 2015 paper by a group at Google.

Access follows the same logic. Training jobs should read only the tables they need, and secrets should live outside the repository. The ability to promote a model should belong to the pipeline and a few named people.

## Retiring a model

Models rarely receive a proper ending. Decide at launch what would justify switching one off: the metric falls below the simple baseline, the process it supports disappears or maintenance costs exceed the benefit. Before removal, list the systems that consume its output, announce a date and keep the final version archived.

An incident review closes the loop. Describe what happened, how it was detected, how long recovery took and which single change would have prevented it. Turn that change into an automated test, so that the next version of the system starts with one weakness fewer."""

MEDIUM = SMALL + "\n\n" + _MEDIUM_EXTRA
LARGE = MEDIUM + "\n\n" + _LARGE_EXTRA

_STAGE_TABLE = """## Stage summary

| Stage | Output | Check before moving on |
|-------|--------|------------------------|
| Data | Versioned dataset | Schema and range tests pass |
| Training | Candidate model | Run can be reproduced |
| Evaluation | Report per segment | Beats the current model |
| Deployment | Registered version | Rollback has been rehearsed |
| Monitoring | Dashboard and alerts | Each alert has an owner |"""

_DRIFT_TABLE = """## Drift reference

| Index value | Reading | Usual response |
|-------------|---------|----------------|
| Under 0.1 | Stable | None |
| 0.1 to 0.25 | Moderate shift | Inspect the feature |
| Over 0.25 | Major shift | Investigate and consider retraining |"""

_INCIDENT_LIST = """## First checks during an incident

1. Confirm which model version is serving traffic.
2. Compare current inputs with the reference period.
3. Look for changes in upstream sources during the last 24 hours.
4. Roll back if users are affected, then continue the analysis."""

MARKDOWN_SMALL = "\n\n".join([f"# {TITLE}", SMALL, _STAGE_TABLE]) + "\n"
MARKDOWN_MEDIUM = "\n\n".join([f"# {TITLE}", MEDIUM, _STAGE_TABLE, _DRIFT_TABLE]) + "\n"
MARKDOWN_LARGE = (
    "\n\n".join([f"# {TITLE}", LARGE, _STAGE_TABLE, _DRIFT_TABLE, _INCIDENT_LIST])
    + "\n"
)
