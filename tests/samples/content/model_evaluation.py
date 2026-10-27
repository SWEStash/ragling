"""Sample content: evaluating predictive models (English, DOCX)."""

TOPIC = "model_evaluation"
TITLE = "Evaluating Predictive Models: Metrics and Validation"
LANGUAGE = "English"

METADATA = {
    "authors": ["Example Author Three"],
    "tags": ["evaluation", "metrics", "validation"],
    "published_at": "2016-05-21",
}

BM25_ANCHOR_PHRASES = [
    "confusion matrix",
    "precision-recall curve",
    "nested cross-validation",
    "bootstrap resampling",
    "calibration curve",
]

SMALL = """A model is useful only if it performs well on cases it has never seen. Evaluation is the set of habits that turns that sentence into a number we can trust: hold data back, pick a metric that matches the decision, and report how uncertain the result is.

## Counting right and wrong answers

For a yes-or-no classifier, the confusion matrix counts four outcomes: true positives, false positives, false negatives and true negatives. Consider an illustrative test set with 1,000 transactions, of which 50 are fraudulent. The model raises 60 alerts and 40 of them are real fraud. That gives 40 true positives, 20 false positives, 10 false negatives and 930 true negatives.

Accuracy is 970 / 1,000 = 97 percent, which sounds excellent until we notice that a model that never raises an alert reaches 95 percent. Precision, the share of alerts that are correct, is 40 / 60 = 0.67. Recall, the share of fraud that is caught, is 40 / 50 = 0.80. Their harmonic mean, the F1 score, is about 0.73. These numbers describe the model far better than accuracy does when one class is rare.

## Splitting the data

The standard arrangement uses three parts. The training set fits the parameters, the validation set guides choices such as model type or depth, and the test set is opened once, at the end. If the test set influences any choice, its score becomes optimistic and nobody can say by how much.

With little data, a single split is noisy. K-fold cross-validation divides the data into k parts, trains k times and leaves a different part out each time. With k = 5, every model trains on 80 percent of the rows and each row is used for validation exactly once. Stratified folds keep the class proportions similar in all parts.

Rows that belong together must stay together. If one patient contributes ten images, putting some in training and others in validation lets the model recognize the patient rather than the illness. Grouped folds prevent it. For data ordered in time, train on the past and validate on the future; random shuffling would leak tomorrow into today.

## Choosing a threshold

Many classifiers output a score, and a threshold converts it into a decision. The default of 0.5 has no special authority. If the scores are reliable probabilities, a false positive costs 1 unit and a false negative costs 9, the cheapest policy is to act whenever the probability exceeds 1 / (1 + 9) = 0.10.

Threshold selection belongs to the validation set. Tuning it on the test set is a quiet form of leakage and usually makes the final report look better than the deployed system.

## Always compare with a baseline

Report a simple reference next to the model: the majority class, last week's value or a short set of rules. An improvement of two points over a strong baseline can matter more than a score of 0.95 with nothing beside it."""

_MEDIUM_EXTRA = """## Curves instead of single points

A curve shows behavior across all thresholds. The ROC curve plots recall against the false positive rate, and its area can be read as a ranking probability: pick one positive and one negative at random, and the area is the chance that the positive receives the higher score. A value of 0.5 means random ordering and 1.0 means perfect ordering.

When positives are scarce, the precision-recall curve is usually more informative, because it ignores true negatives. Return to the fraud example: 20 false alarms out of 950 legitimate transactions is a false positive rate of only 2.1 percent, yet a third of the alerts are wrong. The first number looks comfortable and the second one describes the analyst's day. The baseline also differs: a random ranker has an average precision close to the share of positives, here 0.05.

## Are the probabilities honest?

Good ranking does not imply good probabilities. A calibration curve groups predictions into bins and compares the average predicted probability in each bin with the observed frequency of positives. Points on the diagonal mean that events predicted at 70 percent happen about 70 percent of the time. Points under the diagonal reveal overconfidence.

Expected calibration error condenses the picture into one number. Suppose 200 predictions average 0.70 and turn out positive 60 percent of the time, while another 300 average 0.90 and turn out positive 85 percent of the time. The weighted gap is (200 × 0.10 + 300 × 0.05) / 500 = 0.07. Temperature scaling, which divides the logits by one fitted constant, often repairs overconfident neural networks without altering which class is chosen.

## Selecting a model without fooling yourself

Trying many settings and reporting the best validation score produces an inflated estimate, since the winner was partly lucky. The remedy is nested cross-validation: an inner loop chooses the settings and an outer loop measures the entire procedure on data the inner loop never touched. The price is computation. With 5 outer folds, 3 inner folds and 20 candidate settings, the search needs 300 fits, plus 5 final refits, for a total of 305.

The outer score describes the selection procedure, not one specific model. Different outer folds may choose different settings, and large disagreement among them is a warning that the search is unstable.

## How sure are we?

Every test score is an estimate. A practical way to express doubt is bootstrap resampling: draw rows from the test set with replacement until the sample has the original size, compute the metric, and repeat perhaps 2,000 times. The 2.5th and 97.5th percentiles of those values form an approximate 95 percent interval. The recipe works for F1, median error and other metrics that lack a simple formula.

For accuracy, a rough formula is enough. An accuracy of 0.90 measured on 400 cases has a standard error near 0.015, so the 95 percent interval spans about 0.87 to 0.93. A rival model scoring 0.91 on the same 400 cases has not clearly won.

When rows are correlated, resample whole groups such as patients or users. Resampling individual rows would treat related rows as independent and return an interval that is too narrow."""

_LARGE_EXTRA = """## Metrics for numeric targets

Regression errors can be summarized in several ways, and each one encodes a preference. Take four illustrative absolute errors: 1, 2, 3 and 10. The mean absolute error is 4.0, while the root mean squared error is about 5.34. The gap between them comes from the single large miss, because squaring gives big errors extra influence. Choose the squared version when large misses hurt disproportionately, and the absolute version when all units of error cost the same.

The coefficient of determination compares the model with a constant that always predicts the mean. A value of 0.75 means that the squared error is one quarter of the error made by that constant. A negative value is possible on new data and means the constant was better.

Percentage errors read well in reports but misbehave near zero. If actual demand is 1 unit and the forecast is 3, the error is 200 percent, although the business impact may be trivial. Scaling the error by that of a naive forecast is a safer choice for collections of series with very different volumes.

## More than two classes

With several classes, averages hide different stories. Macro averaging computes the metric per class and gives every class the same weight. If recall is 0.9, 0.6 and 0.3 for three classes, macro recall is 0.6 regardless of how common each class is. Micro averaging pools all decisions first, so frequent classes dominate. Weighted averaging lies in between, using class counts as weights.

Publish the per-class table along with the average. A weak class is often the reason the project exists, as when a rare defect matters more than ten common ones.

## Ranking and retrieval

Search and recommendation systems return ordered lists, so position matters. Precision at k asks what share of the first k results is relevant. Mean reciprocal rank looks at the first relevant result only: if it appears at positions 1, 2 and 4 for three queries, the score is (1 + 0.5 + 0.25) / 3, about 0.58. Normalized discounted cumulative gain accepts graded relevance and reduces the credit of items placed lower on the page.

For systems that generate text from retrieved passages, evaluate the two stages separately. Retrieval recall reveals whether the evidence was available, and faithfulness reveals whether the answer stuck to it. A single overall grade cannot tell which stage failed.

## Comparing two models

Two models tested on the same rows should be compared in pairs. McNemar's test uses only the rows where the models disagree. Suppose model A is right and model B wrong on 28 rows, with the reverse on 12 rows. The continuity-corrected statistic is (|28 - 12| - 1)² / 40 = 5.6, larger than the 3.84 cutoff for a 5 percent level, so the difference is unlikely to be chance alone.

Statistical significance is not the same as importance. With a million rows, a gain of 0.05 points can be significant and still not justify a slower service. State the smallest improvement worth paying for before running the comparison.

## Leakage, the silent error

Leakage happens when training uses information that will not exist at prediction time. A column filled in after the outcome is the classic case: "account closure reason" predicts churn perfectly because it is written after the customer leaves. Preprocessing can leak as well. Computing means, scaling factors or selected columns on the complete dataset before splitting passes information from validation rows into training rows. Fit every transformation inside the fold.

Duplicates deserve a specific check. If near-identical documents appear on both sides of the split, the score measures memory. A result that seems too good is best treated as a bug until someone explains it.

## Looking beyond the average

Overall metrics can conceal groups that receive poor service. Break results down by region, device, language or age band, and show the number of rows in each slice so that tiny groups are not overinterpreted. A model with 0.92 overall recall might reach only 0.70 for the newest customers.

Error analysis gives the numbers context. Read 50 mistakes and sort them into causes: wrong label, missing information, ambiguous case, true model failure. Teams are often surprised to find that a sizable share are label errors, in which case cleaning data beats tuning models.

Finally, offline success is a hypothesis about the real world. A controlled experiment, where users are randomly assigned to the old or the new system, is the test that decides whether a better metric leads to a better outcome."""

MEDIUM = SMALL + "\n\n" + _MEDIUM_EXTRA
LARGE = MEDIUM + "\n\n" + _LARGE_EXTRA
