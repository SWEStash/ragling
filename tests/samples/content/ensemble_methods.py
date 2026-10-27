"""Sample content: ensemble methods (English, ZIP with a TXT and an MD part)."""

TOPIC = "ensemble_methods"
TITLE = "Ensemble Methods: Combining Many Models"
LANGUAGE = "English"

METADATA = {
    "authors": ["Example Author Twelve", "Example Author Thirteen"],
    "tags": ["ensembles", "decision trees", "boosting"],
    "published_at": "2023-06-12",
}

BM25_ANCHOR_PHRASES = [
    "random forest",
    "gradient boosting",
    "out-of-bag error",
    "stacked generalization",
    "bootstrap resampling",
]

SMALL = """An ensemble combines the predictions of several models. The aim is not to find one perfect expert but to gather models whose mistakes are different, so that the group is right more often than its members.

## Why a group can win

Take three classifiers that are each correct 70 percent of the time and whose errors are independent. A majority vote is correct when at least two are correct, which happens with probability 0.343 + 0.441 = 0.784. With five such classifiers the figure rises to about 0.837. The numbers are illustrative and independence is an ideal: models trained on the same data share mistakes, so real gains are smaller.

If the members were correct only 40 percent of the time in a two-class problem, voting would make things worse. An ensemble amplifies whatever tendency its members share.

## Bagging

Bagging builds diversity by changing the training data. It applies bootstrap resampling: from n rows, draw n rows with replacement, train a model and repeat. The predictions are then averaged, or put to a vote. Each sample contains about 63 percent of the distinct rows, since the chance that a given row is never drawn approaches 0.368.

The technique helps unstable models most. A deep decision tree can change completely when a few rows change, so averaging a hundred of them removes much of that instability. A linear regression barely changes, and bagging it brings little.

## Random forests

A random forest adds a second source of variety. At every split, the tree may consider only a random subset of the columns. For classification, a frequent default is the square root of the number of columns, so 5 candidates when there are 25. Without this restriction, one dominant column would open nearly every tree and the trees would look alike.

Forests need little tuning. Adding trees does not cause overfitting in the way adding depth does; the error settles at a plateau, and beyond it more trees only cost time and memory. Several hundred trees is a reasonable starting point.

## Boosting

Boosting works in sequence. Each new model concentrates on what the previous ones got wrong. AdaBoost, from the 1990s, increases the weight of misclassified rows. A model with a weighted error of 0.20 receives a voting weight of 0.5 × ln(0.80 / 0.20) = 0.69; one with an error of 0.50 receives zero, because it is no better than a coin.

While bagging trains strong, unstable models in parallel, boosting trains weak, simple models one after another. The first mainly reduces variance. The second mainly reduces bias, and it can overfit if it runs for too long.

## When a single model is better

An ensemble costs more to store, run and explain. If a single tree or a linear model is within the tolerance of the project, choose it. The extra half point has a price every time the service answers a request."""

_MEDIUM_EXTRA = """## A free validation estimate

Since every tree in a bagged ensemble misses roughly 37 percent of the rows, those rows can serve as its private test. The out-of-bag error predicts each row using only the trees that never saw it and then averages the mistakes. With a few hundred trees it is usually close to a cross-validated estimate and requires no extra training.

It has limits. If rows are related, for example several visits by one patient, a tree may have seen the patient's other visits and the estimate becomes optimistic. Grouped sampling or an ordinary grouped split solves the problem.

## Boosting on residuals

In gradient boosting, each new tree is fitted to the negative gradient of the loss. For squared error, this is simply the residual. An illustrative example with targets 10, 20 and 30 begins with the mean, 20. The residuals are -10, 0 and 10. If the next tree fits them perfectly and the learning rate is 0.1, the predictions become 19, 20 and 21, and the residuals shrink to -9, 0 and 9.

Three settings matter most: the learning rate, the number of trees and the depth of each tree. A smaller learning rate needs more trees and often generalizes better. Depths from 3 to 8 are typical. The practical recipe is to fix a small rate, such as 0.05, and stop adding trees when the validation error has not improved for 50 rounds.

Popular libraries follow this scheme with different engineering choices. XGBoost adds explicit penalties on the leaves and uses second-order information. LightGBM groups numeric values into histogram bins and grows the leaf that promises the largest gain. CatBoost handles categories by means of an ordered form of target encoding, in which each row uses only the rows that come before it in a random order, so its own answer does not leak into the feature.

## Learning how to combine

The method called stacked generalization, described by Wolpert in 1992, trains a second model on the predictions of the first ones. The base models might be a forest, a linear model and a neural network. The second-level model, often a regularized linear regression, learns how much to trust each.

The inputs of the second level must be out-of-fold predictions. If the base models predicted rows they were trained on, the most overfitted one would look the best and receive most of the trust. With five folds, each base model is trained five times to produce clean predictions for all rows, and once more on the full training set for later use.

Blending is a lighter version that reserves a single holdout portion, perhaps 10 percent, to train the combiner. It is simpler but wastes data.

## Hard and soft votes

A hard vote counts labels and a soft vote averages probabilities. Suppose three models give probabilities of 0.90, 0.40 and 0.40 for the positive class. With a threshold of 0.5, the hard vote is negative by two to one. The average is 0.57, so the soft vote is positive. Soft voting uses confidence, which is helpful only when the probabilities are well calibrated.

## Reading importances

Forests usually report an importance based on how much each column reduces impurity. That score is computed on training data and favors columns with many distinct values; even a random identifier can rank high. Permuting a column on held-out data and measuring the loss of performance is slower and more trustworthy."""

_LARGE_EXTRA = """## The role of correlation

The benefit of averaging depends on how similar the members are. If all models have variance v and every pair has correlation r, the average of M models has variance r × v + (1 - r) × v / M. With r = 0.8 and v = 1, a hundred models still have a variance of 0.802, barely better than the 0.82 obtained with ten. With r = 0.2, ten models reach 0.28.

So the search for diversity is worth more than the search for quantity. Different algorithms, different feature sets, different training periods and different random seeds all help, roughly in that order. Changing the seed of a single algorithm is the weakest of the four, though it is the easiest.

Diversity has a cost if it comes from poor models. Adding a member that is both weak and similar to the rest lowers the result. A quick test is to calculate the correlation between the errors of two candidates on validation data and keep the pair only when both are accurate and their errors differ.

## Extremely randomized trees

A variant from 2006, extremely randomized trees, goes one step beyond the forest. It draws the cut points at random and keeps the best of those random cuts. Training is faster because there is no exhaustive search for the ideal cut. Individual trees are slightly worse, but they are less correlated, so the average can match a forest or improve on it. The usual version trains each tree on all rows rather than on a resampled set, which means there are no left-out rows to use for validation.

## Controlling overfitting in boosting

Boosting can keep reducing the training error long after the validation error has begun to rise. Besides early stopping, there are several brakes. Row subsampling gives each tree a random share of the data, commonly between 50 and 80 percent. Column subsampling restricts the available columns. A minimum number of rows per leaf prevents rules that describe two or three cases. Penalties on leaf values shrink extreme predictions.

Tune in a sensible order. Set the learning rate and use early stopping to find the number of trees; then adjust depth and leaf size; then the subsampling rates; and finally lower the learning rate and repeat the early stopping step. The validation set that stops the training is no longer neutral, so the final score must come from different data.

Noisy labels deserve attention. Because each stage chases remaining errors, mislabeled rows attract more and more effort. Losses that grow slowly for large errors, such as Huber loss in regression, reduce this effect. Methods based on averaging are more tolerant of bad labels.

## Constraints and explanations

Business knowledge can be imposed on boosted trees. A monotonic constraint forces the prediction to rise, or never fall, when a chosen column increases. A price model may be required never to assign a lower value to a larger apartment when everything else is equal. The constraint costs little accuracy when the knowledge is true and it prevents embarrassing exceptions.

To explain individual predictions, methods based on Shapley values share the difference between a prediction and the average prediction among the columns. For an illustrative house valued at 230 when the average is 200, the contributions might be +25 for size, +10 for location and -5 for age, which add up to 30. The values describe how the model behaves and do not prove that a column causes the outcome.

## Cost at prediction time

A tree is cheap to evaluate. An ensemble of 500 trees with depth 8 needs at most 4,000 comparisons per row, usually a tiny fraction of a millisecond in optimized code. Memory can matter more: fully grown forests on millions of rows can occupy gigabytes, since each tree may have a leaf for nearly every row. Limiting depth or leaf size often reduces memory by a large factor with a small loss of accuracy.

Combining large neural networks is another story, because every member multiplies the cost. Common shortcuts are averaging the weights of several checkpoints from the same run into one network, or training a small network to imitate the group. Both keep part of the benefit while serving a single model.

## Limits of trees

Tree ensembles predict averages of training targets inside each leaf, so they cannot extrapolate. If the highest price in training is 500, a forest will never predict 600, even when a trend clearly points there. For growing series, model the change instead of the level, or combine the trees with a linear trend.

They are also poor at raw images, sound and long text, where neighboring values form patterns that a single-column cut cannot capture. Neural networks are the natural option there, and their outputs can still join a stacked ensemble as additional columns.

## Practical guide

For a new tabular problem, begin with a simple linear baseline and a forest with default settings. They reveal how much signal there is and whether nonlinear structure matters. Then tune a boosted model under a fixed budget, say 50 trials, and compare all three on the same folds.

Consider stacking only if the boosted model and another model of a different type obtain similar scores with different mistakes. Multi-level ensembles win competitions decided by the fourth decimal, but in a product they multiply the pieces that can break. Every base model needs its own features, monitoring and retraining schedule.

Whatever the choice, record the gain over the simplest candidate. If a forest of 300 trees improves recall by 6 points, its cost is easy to defend. If a three-level stack adds 0.2 points over that forest, the simpler system is normally the better product."""

MEDIUM = SMALL + "\n\n" + _MEDIUM_EXTRA
LARGE = MEDIUM + "\n\n" + _LARGE_EXTRA

# Second file of the ZIP: a quick reference that complements the prose.
MARKDOWN_SMALL = f"""# {TITLE}: quick reference

| Method | Training order | Mainly reduces |
|--------|----------------|----------------|
| Bagging | Parallel | Variance |
| Random forest | Parallel | Variance |
| Boosting | Sequential | Bias |

## Key facts

- A random forest limits the columns considered at each split.
- Bagging relies on bootstrap resampling of the rows.
- Each resampled set holds about 63 percent of the distinct rows.
- Three independent voters with 70 percent accuracy reach 78.4 percent together.
"""

MARKDOWN_MEDIUM = (
    MARKDOWN_SMALL
    + """
## Validation and combination

- The out-of-bag error uses the rows that a tree did not see.
- In gradient boosting, a small learning rate needs more trees.
- Stacked generalization trains a combiner on out-of-fold predictions.
- CatBoost relies on an ordered form of target encoding for categories.

| Setting | Typical starting value |
|---------|------------------------|
| Trees in a forest | Several hundred |
| Boosting learning rate | 0.05 |
| Boosting tree depth | 3 to 8 |
| Early stopping patience | 50 rounds |
"""
)

MARKDOWN_LARGE = (
    MARKDOWN_MEDIUM
    + """
## Decision guide

1. Fit a linear baseline and a forest with default settings.
2. Tune a boosted model within a fixed number of trials.
3. Try stacking only when two different models make different mistakes.
4. Keep the simplest system whose loss of quality is acceptable.

## Common pitfalls

- Impurity importance favors columns with many distinct values.
- Trees cannot predict beyond the range of the training targets.
- Boosting concentrates on mislabeled rows if it runs too long.
- Averaging highly correlated models brings little improvement.
"""
)
