# Data Quality Checks Catalog

Last revised April 20, 2026. Owner of the catalog: Data Governance. Owners of the individual checks are listed with them.

Every candidate release of a dataset passes through these checks before it receives a version number. The checks run on the complete files, not on samples, unless the description says so. A dataset builder can run them at any time, and it is wise to do so early.

## Severities

- **Block.** The release cannot be published until the check passes or a waiver has been signed.
- **Warn.** The release can go ahead, but the finding has to be explained in the datasheet.
- **Info.** Recorded for later comparison. Nobody has to respond.

## Checks for all datasets

| Check | What is measured | Threshold | Severity | Owner |
|---|---|---|---|---|
| DQ-101 | Columns and types match the declared schema | no differences | Block | Data Governance |
| DQ-104 | Nulls in a required column | at most 0.5% | Block | dataset steward |
| DQ-107 | Exact duplicate rows | at most 0.1% | Block | dataset steward |
| DQ-109 | Test rows with a near duplicate in train | at most 0.5% | Block | dataset steward |
| DQ-112 | Change in row count per source compared with the previous version | at most 40% either way | Warn | dataset steward |
| DQ-118 | Timestamps later than the export date | none | Block | Data Governance |
| DQ-130 | Direct identifiers found in the audit sample | at most 3 in 2,000 | Block | Data Governance |
| DQ-133 | Synthetic rows in validation or test | none | Block | Data Governance |
| DQ-139 | Days between the newest record and the release | at most 120 | Info | dataset steward |

For DQ-109, "near duplicate" uses the similarity method given in the datasheet of the dataset. For time series it does not apply, because the splits are by date.

A column counts as required if the schema says `required: true`. Teams have been known to make a column optional to get past DQ-104. The catalog owner looks at schema changes for this reason.

## Checks for particular datasets

| Check | Dataset | What is measured | Threshold | Severity | Owner |
|---|---|---|---|---|---|
| DQ-115 | TicketBank | Tickets in the smallest label | at least 5,000 | Warn | language models team |
| DQ-116 | TicketBank | Change of any label's share against the previous version | at most 3 points | Warn | language models team |
| DQ-121 | ShelfSeries | Rows with negative units | at most 1.0% | Warn | forecasting team |
| DQ-122 | ShelfSeries | Expected days without a store record | at most 3.0% | Block | forecasting team |
| DQ-124 | LedgerGraph | Edges pointing to a node that does not exist | at most 0.05% | Block | fraud team |
| DQ-127 | LedgerGraph | Days between the last transaction and the label freeze | at least 45 | Block | fraud team |
| DQ-136 | DocPairs | Evidence found word for word in the passage | at least 98.5% | Block | language models team |
| DQ-137 | DocPairs | Records from the most used document | at most 400 | Block | language models team |

DQ-136 compares after collapsing whitespace. It leaves case and punctuation as they are, and curly quotes are the usual culprit when it fails.

DQ-122 is calculated per customer as well. A customer above 5% is listed in the report by name even when the overall figure passes.

## Order and duration

The schema check runs first, and if it fails nothing else starts. The rest run side by side. On TicketBank the full set takes about 25 minutes. On LedgerGraph it takes close to three hours, most of it spent on DQ-124. The audit behind DQ-130 is done by people and must be finished before the final run; its result is entered by hand.

Reports are stored with the release for as long as the dataset exists. Each has a run identifier of the form `dq-YYYYMMDD-nnn`. Quote it when asking for help.

## Waivers

A blocking check can be waived when the finding is understood and harmless for the intended use. The waiver needs two signatures, the owner of the check and Beatrice Nolan, and it expires after 14 days. If the release has not been published by then, the check is run again and the discussion starts from the beginning. Waivers are quoted in full in the datasheet.

Three checks cannot be waived by anyone: DQ-118, DQ-130, and DQ-133.

A warning needs no signature. It needs an explanation of two or three sentences in the "Known issues" section of the datasheet. "Expected" is not an explanation.

## Proposing or changing a check

Open a request in #data-quality with a real example of a problem that the check would have caught. New checks run as Info for two releases of the dataset they concern before they may block. Thresholds are changed only by the owner of the check. A change made while a release is failing the same check has to be approved by a second team lead as well.

Numbers of retired checks are not reused. DQ-103 and DQ-111 are retired: the first compared file sizes and the second looked for unusual characters, and both produced mainly false alarms.

## Responding to a failure

1. Read the report. It includes up to 50 example rows by identifier.
2. Find out if the problem is in the source or in our processing. In our experience it is ours two times out of three.
3. Fix it in the build code and never by editing the output files.
4. Rebuild and run the full set, not just the failed check.

Ask the owner of the check if you are stuck for more than a day.
