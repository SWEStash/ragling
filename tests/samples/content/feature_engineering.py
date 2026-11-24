"""Sample content: feature engineering (English, XLSX).

The spreadsheet is built from TABLES. Besides the technique tables, each size
carries a "Notes" sheet with the full prose, so the generated file supports the
same questions as the plain-text variants.
"""

TOPIC = "feature_engineering"
TITLE = "Feature Engineering for Tabular Data"
LANGUAGE = "English"

METADATA = {
    "authors": ["Example Author Six"],
    "tags": ["features", "preprocessing", "tabular data"],
    "published_at": "2018-02-14",
}

BM25_ANCHOR_PHRASES = [
    "one-hot encoding",
    "target encoding",
    "feature hashing",
    "Gaussian kernel",
    "training-serving skew",
]

SMALL = """Feature engineering is the work of turning raw records into inputs a model can use. For tables, it often matters more than the choice of algorithm: a linear model with the right ratio can beat a complex model that has to discover that ratio by itself.

## Numeric columns

Models that rely on distances or gradients are sensitive to scale. Standardization subtracts the mean and divides by the standard deviation, so a value of 65 in a column with mean 50 and deviation 10 becomes 1.5. Min-max scaling maps the range to 0 and 1; with limits of 20 and 80, the value 50 becomes 0.5. A single extreme value can squeeze everything else into a corner, in which case scaling by the median and the interquartile range is safer.

Decision trees do not need any of this. They only ask whether a value is above or below a cut, so a transformation that preserves order leaves the splits essentially unchanged.

Skewed amounts such as income or page views benefit from a logarithm. Using log(1 + x) keeps zeros valid: 0 stays 0 and 1,000 becomes about 6.91. The transformed column makes a change from 10 to 20 comparable to a change from 1,000 to 2,000.

## Categorical columns

The standard treatment for a category with few levels is one-hot encoding, which creates a binary column per level. A color column with red, green and blue becomes three columns with exactly one of them set to 1. Linear models with an intercept should drop one level, because the full set always adds up to 1 and the coefficients would not be unique.

Ordered categories are different. Sizes small, medium and large can be stored as 1, 2 and 3, since the order carries meaning. Doing the same with cities would invent an order that does not exist.

## Dates and cycles

A timestamp is rarely useful as it is. Extract the hour, the day of the week, the month, holidays and the time elapsed since an event. For cyclical quantities, use a pair of values, sin(2πh / 24) and cos(2πh / 24) for hour h. Then 23:00 and 00:00 are neighbors, about 0.26 apart, rather than 23 units away from each other.

## Missing values

An empty cell can be information. A missing income may mean that the applicant declined to answer. Fill the gap with the training median and add a binary column that records the absence, so the model can use both signals. Compute the median from training rows only; otherwise the validation rows influence the fill value.

## A first checklist

Ask three questions about each feature. Will it be available at the moment of prediction? Does it mean the same thing in every source? Can somebody explain why it should help? A feature that fails the first question must be removed, however good the validation score looks."""

_MEDIUM_EXTRA = """## Categories with many levels

A column with 10,000 postal codes would create 10,000 binary columns. One alternative is target encoding, which replaces each level with the average outcome seen for that level in training. Rare levels are unreliable, so the average is pulled toward the global mean: (n × level mean + m × global mean) / (n + m). In an illustrative case with n = 4 rows, a level mean of 0.75, a global mean of 0.20 and m = 16, the encoded value is (3.0 + 3.2) / 20 = 0.31.

The danger is that a row helps compute its own feature. The model then learns to trust a value that contains the answer. The cure is to encode every row using folds that exclude it, and to encode new data with statistics from the complete training set.

A second alternative is feature hashing. A hash function assigns each level to one of a fixed number of columns, for example 2 to the power of 18, or 262,144. No dictionary has to be stored and unseen levels cause no error. Two levels can collide in the same column, and it becomes difficult to trace a coefficient back to a level.

## Nonlinear features for simple models

A linear model can draw curves if its inputs are curved. Polynomial terms and products are the direct approach, but they multiply quickly: 10 columns generate 45 pairwise products.

Another approach measures how close a point is to a set of landmarks. With the Gaussian kernel, each landmark yields the feature exp(-γ d²), where d is the distance to it. With γ = 0.5 and a distance of 2, the feature equals 0.135. A linear model over a dozen such features can describe bumps and valleys. Landmarks are commonly the centers found by k-means, and columns must be scaled beforehand because the distance mixes them.

Binning is the simplest option. Splitting age into quantile bins lets a linear model give each group its own effect, at the price of artificial jumps at the edges.

## Text columns

Short text can become counts of words. TF-IDF adjusts those counts by how rare the word is. With the form ln(N / df), a word present in 10 of 1,000 documents gets a weight of 4.61, and a word present in all of them gets 0. Pairs of consecutive words recover some of the order that counting throws away.

## Consistency between training and production

A feature must be computed the same way when the model learns and when it answers. The gap between the two paths is called training-serving skew, and it has many small causes: the batch job rounds to days and the service rounds to hours, or one treats empty text as missing and the other as a category. The model code is correct, the offline score is high, and live results disappoint.

Three habits reduce the risk. Share one implementation between both paths. Save fitted values such as means and vocabularies with the model. Log the features used for live predictions and compare a sample with the values the batch job would have produced."""

_LARGE_EXTRA = """## Aggregates over history

Many strong features summarize past behavior: purchases in the last 30 days, average ticket, days since the last login, the ratio of this week's activity to the monthly average. Each needs a clear window and a clear reference moment. "Purchases in the last 30 days" must count backward from the prediction time, never from the day the report was generated.

This is the purpose of a point-in-time join. For a training example dated June 10, the join picks the latest value known on or before June 10. Joining with today's table would bring in facts recorded later. The result is a model that looks brilliant in development and mediocre in production.

Ratios and differences often say more than levels. A balance of 5,000 means little alone, whereas a balance equal to 0.2 of the usual level suggests a change. Protect ratios against division by zero and decide explicitly what the result should be when the denominator is missing.

## Outliers

First decide whether an extreme value is an error or a rare truth. An age of 250 is an error and should become missing. A purchase of 80,000 may be a legitimate corporate order. For legitimate extremes, clipping at the 1st and 99th percentiles limits their influence while keeping the row. Learn the limits from training data and store them.

Some projects should do the opposite. In fraud detection, the unusual value is the signal, and clipping would erase it. Keep the original column or add a flag that marks clipped rows.

## Selecting features

More columns bring more cost, more failure points and sometimes worse predictions. Filter methods rank each column by a statistic such as mutual information with the target. They are fast but look at columns one at a time, so they can keep two copies of the same signal and drop a pair that is useful only in combination.

Embedded methods select during training. An L1 penalty drives some coefficients to exactly zero, so the surviving columns form the selection. When two columns are strongly correlated, the penalty may keep either one, and the choice can change from sample to sample.

Permutation importance works with any model. Shuffle one column in the validation set and measure how much the score falls. If accuracy moves from 0.86 to 0.81, the column is worth about 5 points to this model. Correlated columns share the credit: shuffling one leaves the other available, so both can appear unimportant.

Ablation is the most honest test. Remove a group of related features, train again and compare. If the difference is within noise, delete the group and the pipeline that feeds it.

## Reducing dimensions

Principal component analysis builds new columns that are uncorrelated combinations of the original ones, ordered by the variance they capture. Suppose 40 sensor columns are summarized by 6 components that retain 95 percent of the variance. The model gets a smaller input, but each component mixes many sensors and is harder to explain. Standardize first, or the column with the largest units will dominate.

High variance does not guarantee usefulness. The method never looks at the target, so a low-variance direction that separates the classes can be thrown away.

## Fitting transformations correctly

Every transformation that learns from data must be fitted inside the training part of each split: scalers, imputers, encoders, selectors and components alike. Wrapping these steps and the model in one pipeline object enforces the rule, because cross-validation then refits the whole chain in every fold.

The same object solves deployment. Saving the fitted pipeline as one artifact guarantees that the scaling used in production matches the scaling used in training. Saving the model alone and rewriting the preprocessing by hand invites errors.

## Documenting and sharing

Give each feature an owner, a definition, a unit, a refresh schedule and a list of the models that use it. A feature store can hold this catalog and serve identical values to training and online requests. A small team does not need a dedicated product; a tested library and a well-described table cover the same needs at low cost.

Review the catalog on a schedule. Sources change, units change, and a category may gain a new level after a product launch. Simple monitors catch most of it: the share of missing values, the number of distinct levels, and the minimum and maximum of each numeric column. An alert when missing values jump from 2 to 30 percent is worth more than a complicated model that silently receives broken inputs.

## When to stop

Automated tools can generate thousands of candidate columns. Each additional candidate raises the odds that one looks good by luck, so keep an untouched test set and prefer features with a plausible explanation. A short list that people understand is easier to maintain than a long one with a tiny advantage."""

MEDIUM = SMALL + "\n\n" + _MEDIUM_EXTRA
LARGE = MEDIUM + "\n\n" + _LARGE_EXTRA


def _notes(text: str) -> list[list[str]]:
    """Turn prose with '## ' headings into [section, text] rows."""
    rows = [["Section", "Text"]]
    section = "Overview"
    for block in text.split("\n\n"):
        if block.startswith("## "):
            section = block[3:]
        else:
            rows.append([section, block])
    return rows


_TECHNIQUES = [
    ["Technique", "Input type", "Main benefit", "Main risk"],
    [
        "Standardization",
        "Numeric",
        "Puts columns on a common scale",
        "Sensitive to extreme values",
    ],
    [
        "Min-max scaling",
        "Numeric",
        "Bounds values between 0 and 1",
        "One outlier compresses the rest",
    ],
    [
        "Log transform",
        "Skewed numeric",
        "Reduces long right tails",
        "Undefined for negative inputs",
    ],
    [
        "One-hot encoding",
        "Few categories",
        "Adds no artificial order",
        "Too many columns for large vocabularies",
    ],
    [
        "Sine and cosine pair",
        "Cyclical",
        "Keeps the end and start of a cycle close",
        "Two columns must be read together",
    ],
    [
        "Missing indicator",
        "Any",
        "Preserves the fact that data was absent",
        "Extra column per source field",
    ],
    [
        "Target encoding",
        "Many categories",
        "One compact numeric column",
        "Leaks the answer without out-of-fold values",
    ],
    [
        "Feature hashing",
        "Many categories",
        "Fixed width and no dictionary",
        "Collisions hide the original level",
    ],
    [
        "Gaussian kernel features",
        "Numeric",
        "Lets linear models fit curves",
        "Needs scaling and a choice of gamma",
    ],
    [
        "Quantile binning",
        "Numeric",
        "Simple nonlinear effects",
        "Artificial jumps at bin edges",
    ],
    ["TF-IDF", "Text", "Downweights common words", "Ignores word order"],
    [
        "Rolling aggregate",
        "Event history",
        "Summarizes recent behavior",
        "Window may include future events",
    ],
    [
        "Percentile clipping",
        "Numeric",
        "Limits the influence of extremes",
        "Erases rare but real signals",
    ],
    [
        "L1 selection",
        "Many columns",
        "Sets some coefficients to zero",
        "Unstable with correlated columns",
    ],
    [
        "Permutation importance",
        "Any fitted model",
        "Works with any algorithm",
        "Correlated columns share credit",
    ],
    [
        "Principal components",
        "Correlated numeric",
        "Fewer uncorrelated columns",
        "Components are hard to explain",
    ],
]

_EXAMPLES = [
    ["Technique", "Illustrative input", "Result"],
    ["Standardization", "x=65, mean=50, sd=10", 1.5],
    ["Min-max scaling", "x=50, min=20, max=80", 0.5],
    ["Log transform", "log(1 + 1000)", 6.909],
    ["Sine and cosine pair", "distance between 23:00 and 00:00", 0.261],
    ["Target encoding", "n=4, level mean=0.75, global mean=0.20, m=16", 0.31],
    ["Gaussian kernel features", "gamma=0.5, d=2", 0.135],
    ["TF-IDF", "ln(1000 / 10)", 4.605],
    ["Pairwise products", "10 columns", 45],
    ["Permutation importance", "accuracy 0.86 falls to 0.81", 0.05],
    [
        "Principal components",
        "40 columns reduced to 6 components",
        "95 percent of variance",
    ],
]

_CHECKS = [
    ["Check", "Question", "Action if it fails"],
    ["Availability", "Does the value exist at prediction time?", "Remove the feature"],
    ["Consistency", "Do batch and online paths agree?", "Share one implementation"],
    [
        "Fit scope",
        "Were statistics learned on training rows only?",
        "Move the step inside the pipeline",
    ],
    [
        "Freshness",
        "Is the refresh schedule documented?",
        "Assign an owner and a schedule",
    ],
    [
        "Missing share",
        "Did missing values jump, for example from 2 to 30 percent?",
        "Alert and inspect the source",
    ],
]

# Sheet name -> rows (first row is the header), per size.
TABLES = {
    "small": {
        "Techniques": _TECHNIQUES[:7],
        "Examples": _EXAMPLES[:5],
        "Notes": _notes(SMALL),
    },
    "medium": {
        "Techniques": _TECHNIQUES[:12],
        "Examples": _EXAMPLES[:9],
        "Notes": _notes(MEDIUM),
    },
    "large": {
        "Techniques": _TECHNIQUES,
        "Examples": _EXAMPLES,
        "Checks": _CHECKS,
        "Notes": _notes(LARGE),
    },
}
