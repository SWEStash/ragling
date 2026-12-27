# Murmur FAQ for New Data Scientists

Maintained by the platform team. Last updated November 24, 2026. Covers Murmur 5.0.

These are the questions that people really ask in their first month. If yours is missing, ask in #murmur-help. Office hours are on Tuesdays and Thursdays from 1:00 to 2:00 p.m. Mountain Time, on video for both offices.

## Getting started

**What do I get on my first day?**
Viewer access to the workspace of your team and Experimenter access to `sandbox`, a workspace where nothing can break. Your manager requests Experimenter in the real workspace once you have finished the two-hour introduction course.

**What is different about the sandbox?**
Model cards are not required, jobs are limited to 1 GPU and 2 hours, and everything in it is deleted every Sunday at 11:00 p.m. Mountain Time. No exceptions, and there is no backup. Copy what you want to keep.

**How do I install the client?**
`pip install murmur-client` from the internal package index, with Python 3.11 or later. Then `murmur login`, which opens a browser. If the browser does not open because you are on a remote machine, use `murmur login --device`.

**Why am I logged out every morning?**
The client renews your access for up to 12 hours after you log in. Overnight, that period ends. Jobs that are already running are not affected, since they use the job's own identity.

## Running jobs

**Should I use a notebook or a job?**
Notebooks for looking, jobs for anything whose number you will show to somebody. Notebooks run in the interactive queue and close when idle. Results from a notebook cannot be registered as a model version.

**My job says "queued" for an hour. Is it broken?**
Probably not. `murmur job why <id>` explains what it is waiting for. Usually your team's quota is in use. Try a smaller shape first, then the other cluster, then patience. Asking for higher priority is the last option, and only an admin can do it.

**My job was preempted. Did I lose everything?**
No. It saves its state before it stops and starts again from there, as long as your training code calls `murmur.checkpoint()`. The templates do. A hand-written loop does not, until you add it.

**Can I use my own Docker image?**
Yes, if it is built from one of our base images and pushed to the internal registry. Images from public registries are refused. There are three bases: `base-cpu`, `base-torch` and `base-trees`.

**How do I install a package only for one job?**
List it under `extra_packages` in the job file. It is installed at startup, which adds a minute or two. With more than five packages, build an image.

## Data and features

**Where is the data?**
Search the catalog with `murmur data search`. Load it with `murmur.dataset("name", version="...")` and always give the version. Without it you get the newest one, and next month your result will be different.

**Can I copy data to my laptop?**
Samples of up to 10,000 rows from datasets labeled internal. Nothing from datasets labeled restricted. The client enforces this and records each export.

**Do I have to use the feature store?**
For a model that will go to production, yes. For exploring, no. Start with the views that exist, because there are more than you would think: search before you build.

**What does "expired feature" mean?**
The stored value is too old to be trusted. If it happens in a notebook, you are probably asking the online copy when you want the history. Use the offline one for analysis.

## Models

**How do I get my model into production?**
Register it, write its card, make it a Candidate, find an approver, and let a Deployer roll it out. Your first time will take about two weeks, most of it on the card and the load test. The serving team pairs with newcomers on the first rollout.

**Who can approve my model?**
Someone with the Approver role in your workspace, who is not you. If you do not know who that is, `murmur workspace members --role approver` prints the list.

**Can I delete a run that went wrong?**
Your own runs, within 7 days. After that ask an admin. But think again: failed runs save others from the same mistake. Tag it `failed` and write one line about why.

**I made a mistake in a model version. Can I replace the file?**
No. Versions never change. Register a new one, since numbers are free.

## Costs

**Does anybody look at what I spend?**
Every run page shows its cost, and each team sees its total on Mondays. A run estimated above $500 asks for confirmation. Above $5,000 it also needs your team lead. Nobody has ever been in trouble for an honest expensive experiment. A forgotten notebook that holds a GPU over a long weekend is another matter.

**How can I be cheaper?**
Use `spot` for anything that can wait and that saves its state: it is billed at 40 percent of the standard rate. Test on 1 percent of the data first. Stop runs that have clearly gone wrong; early stopping is not cheating.

## Getting help

| Problem | Where |
|---|---|
| Client, runs, registry | #murmur-help |
| Queues, nodes, storage | #gpu-clusters |
| Endpoints, latency | #serving |
| Access and roles | access portal |
| A customer is affected right now | page the on-call, then post |

Include the run id or the request id. Someone from the platform team answers in #murmur-help within 4 business hours. For code questions unrelated to the platform, ask your team: they know the model, and we do not.
