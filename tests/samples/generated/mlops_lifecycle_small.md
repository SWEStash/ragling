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

## Stage summary

| Stage | Output | Check before moving on |
|-------|--------|------------------------|
| Data | Versioned dataset | Schema and range tests pass |
| Training | Candidate model | Run can be reproduced |
| Evaluation | Report per segment | Beats the current model |
| Deployment | Registered version | Rollback has been rehearsed |
| Monitoring | Dashboard and alerts | Each alert has an owner |
