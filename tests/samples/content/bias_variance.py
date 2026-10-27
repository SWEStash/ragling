"""Sample content: the bias-variance trade-off (English, PNG)."""

TOPIC = "bias_variance"
TITLE = "Bias, Variance and Generalization"
LANGUAGE = "English"

METADATA = {
    "authors": ["Example Author Eleven"],
    "tags": ["generalization", "overfitting", "regularization"],
    "published_at": "2022-10-03",
}

BM25_ANCHOR_PHRASES = [
    "irreducible noise",
    "learning curve",
    "regularization strength",
    "nested cross-validation",
    "double descent",
]

SMALL = """Suppose we could collect many training sets from the same source and fit the same kind of model to each one. The predictions for a given input would vary from fit to fit. Two questions follow: is their average correct, and how widely do they spread? The first is about bias and the second is about variance.

## Three parts of the error

For squared loss, the expected error at a point splits into three terms: squared bias, variance and irreducible noise. The last term comes from the world and not from the model. If two identical houses sell for different prices, no function of the recorded features can predict both exactly.

An illustrative calculation helps. The true average value at some input is 10. Four models, trained on four samples, predict 7, 8, 9 and 8. Their mean is 8, so the bias is -2 and its square is 4. The variance of the four predictions is 0.5. If the noise variance is 1, the expected squared error is 4 + 0.5 + 1 = 5.5. Most of it is bias, so averaging more models of this kind would not help much. A more flexible model might.

## Two ways to fail

A model that is too simple underfits: it misses real structure and performs poorly even on training data. A straight line through a daily temperature cycle is an example. A model that is too flexible overfits: it follows accidents of the sample and performs much better on training data than on new data.

Compare the two errors to tell them apart. An illustrative training error of 15 percent with a validation error of 16 percent suggests high bias. A training error of 2 percent with a validation error of 12 percent suggests high variance. The comparison needs a reference: if skilled people also make mistakes in 14 percent of the cases, the first model is already close to the limit.

## Reading a learning curve

A learning curve plots training and validation error against the number of training examples. With high variance, there is a wide gap that narrows as data is added, so collecting more data is worthwhile. With high bias, both lines flatten early at a similar high level, and doubling the data changes almost nothing.

Draw this chart before paying for new labels. A few training runs on 10, 25, 50 and 100 percent of the data can save weeks of annotation.

## What to change

For high bias, add informative features, use a more flexible model or relax the constraints. For high variance, gather more data, simplify the model, add constraints or average several models. Applying a remedy from the wrong list wastes effort, which is why diagnosis comes first."""

_MEDIUM_EXTRA = """## A dial for flexibility

Nearest-neighbor averaging shows the trade-off clearly. If the noise variance is 4 and we average k neighbors, the variance of the prediction is about 4 / k. With k = 1 it is 4, and with k = 16 it falls to 0.25. The cost is that sixteen neighbors include points farther away, whose true values differ, and bias goes up. Small k means flexible and unstable; large k means smooth and possibly wrong.

Linear regression has a similar rule. With p columns, n rows and noise variance s², the average variance of the fitted values is p × s² / n. With 10 columns, 200 rows and s² = 1, it is 0.05. Every extra column adds variance, whether or not it adds information.

## Constraining the model

Regularization accepts some bias in order to remove more variance. Ridge regression penalizes the squared size of the coefficients. For a single centered column whose squares add up to 100, a penalty of 25 multiplies the ordinary estimate by 100 / (100 + 25) = 0.8. The estimate is pulled toward zero and moves less from one sample to another.

The regularization strength decides the balance. At zero, we recover the original model. At a very large value, all coefficients approach zero and the model predicts little more than the mean. Neither extreme is usually best, and the training error cannot identify the optimum, because it always prefers the weakest penalty.

Trees have their own dials: maximum depth, minimum rows per leaf and pruning. Neural networks use weight decay, dropout, data augmentation and early stopping. The names change, but the exchange is the same.

## Choosing the setting

Validation data decides. Try values on a logarithmic grid, such as 0.001, 0.01, 0.1, 1 and 10, and pick the one with the lowest cross-validated error. When several values are practically tied, prefer the simpler model, since the difference is within the noise of the estimate.

The winning score is slightly optimistic because it was selected for being the lowest. To obtain an honest estimate of the entire process, use nested cross-validation, in which the choice is repeated inside each outer training part and the outer part judges the outcome.

## Averaging as a remedy

Averaging reduces variance without raising bias when all the models share the same expected prediction. For M models with individual variance v and pairwise correlation r, the variance of the average is r × v + (1 - r) × v / M. With v = 1, r = 0.3 and M = 10, it equals 0.37. Adding more models only removes the second part, so the floor is 0.3. Lower correlation is more valuable than a larger count.

This is the reason that forests of randomized trees work well. They also provide the out-of-bag error, a validation estimate obtained from the rows each tree did not see during training.

## A modern complication

The classic picture is a U: test error falls as capacity grows, reaches a minimum and rises. Experiments with very large models have revealed double descent, where the error peaks near the capacity at which the training data is fitted exactly and then falls once more. In linear regression without a penalty, the peak appears when the number of columns is close to the number of rows.

The decomposition into three parts remains valid. What changes is the belief that variance must grow forever with the number of parameters. Beyond the peak, many solutions fit the data and the training method tends to select a smooth one. A suitable penalty can flatten the peak entirely."""

_LARGE_EXTRA = """## Estimating the parts by simulation

With real data we have one sample and do not know the true function, so bias and variance cannot be measured directly. A simulation makes them visible. Choose a known function, for instance a sine wave, add noise with a known variance, draw 200 training sets of 30 points and fit the same model to each one. At every test position, the distance between the average prediction and the true curve gives the bias, and the spread of the 200 predictions gives the variance.

Repeat with polynomials of increasing degree. A low degree gives nearly identical curves that all miss the wave in the same way. A high degree gives curves that differ wildly, especially near the ends of the interval, although their average follows the wave closely. The exercise takes a few lines of code and teaches more than a definition.

On real data, a rough substitute is to refit the model on repeated subsamples and measure how much the predictions change. It says nothing about bias, but it exposes unstable models. If a customer's risk score moves between 0.2 and 0.7 depending on the subsample, decisions based on it will be hard to defend.

## Classification is less tidy

The neat sum of three terms belongs to squared error. With zero-one loss, variance does not always hurt. If the average prediction already falls in the right class, instability creates errors. If it falls in the wrong class, instability sometimes produces a correct answer by accident. Several decompositions have been proposed for this case and none is as simple.

The practical message is unchanged. Compare training with validation, study how errors respond to more data, and test one change at a time.

## Data quality and the noise floor

Noise is irreducible only with respect to the features at hand. A new column can turn noise into signal. House prices look less random once the renovation year is recorded. Before concluding that a problem has reached its limit, ask which relevant fact is absent.

Label errors raise the floor as well. If 5 percent of the test labels are wrong at random in a two-class problem, even a perfect model will show about 5 percent error. Asking two people to label the same 200 items is a cheap way to measure disagreement. When annotators agree on just 88 percent of the items, an accuracy target of 97 percent is not realistic without clearer instructions.

## Sample size and complexity

More data reduces variance, usually in proportion to 1 / n for simple parametric models, and leaves bias almost unchanged. For this reason the best degree of flexibility depends on the size of the dataset. A model that is too complex for 500 rows may be just right for 50,000. Retune the settings when the data grows considerably, rather than reusing last year's values.

High dimension makes local methods suffer. To capture 10 percent of uniformly spread points in one dimension, a neighborhood must cover 10 percent of the range. In ten dimensions, it must cover about 79 percent of the range of each variable, because 0.1 to the power 1/10 is 0.79. The neighborhood is no longer local, and averaging over it introduces large bias.

## Bias in a second sense

The word bias has two meanings that should be kept apart. The statistical meaning in this document is the average distance between predictions and truth. The social meaning refers to unfair treatment of groups of people. They can interact: a strongly constrained model may fit the majority well and be systematically wrong for a small group. The overall error looks fine and the harm remains hidden.

Report errors by group, and do not assume that a stronger penalty is neutral. It may reduce total variance and at the same time raise the error for a minority whose pattern differs from the general one.

## A diagnosis routine

A short routine covers most projects. First, set a baseline and estimate the achievable limit, using human performance or repeated measurements. Second, compare the training error with that limit; a large difference points to bias. Third, compare the validation error with the training error; a large difference points to variance. Fourth, compare the test error with the validation error; a large difference suggests too much tuning on the validation set or a change in the data.

Imagine an illustrative project with a limit of 4 percent, training error of 5, validation error of 11 and test error of 12. The gaps are 1, 6 and 1 points. The middle gap dominates, so the next step is to reduce variance through more data, stronger constraints or averaging. Building a larger network at this stage would address a gap of only one point.

Write these four numbers at the top of every experiment report. They keep the discussion focused on the largest gap and discourage changes made only because a technique is fashionable. When the largest gap changes place, the plan should change as well."""

MEDIUM = SMALL + "\n\n" + _MEDIUM_EXTRA
LARGE = MEDIUM + "\n\n" + _LARGE_EXTRA

MARKDOWN_SMALL = f"# {TITLE}\n\n{SMALL}\n"
MARKDOWN_MEDIUM = f"# {TITLE}\n\n{MEDIUM}\n"
MARKDOWN_LARGE = f"# {TITLE}\n\n{LARGE}\n"
