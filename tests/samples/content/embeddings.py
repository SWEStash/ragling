"""Sample content: vector embeddings and similarity search (English, PDF)."""

TOPIC = "embeddings"
TITLE = "Embeddings and Vector Similarity Search"
LANGUAGE = "English"

METADATA = {
    "authors": ["Example Author One", "Example Author Two"],
    "tags": ["embeddings", "vector search", "nlp"],
    "published_at": "2015-03-10",
}

BM25_ANCHOR_PHRASES = [
    "distributional hypothesis",
    "cosine similarity",
    "negative sampling",
    "Gaussian kernel",
    "approximate nearest neighbor",
]

SMALL = """An embedding is a list of numbers that stands in for an object: a word, a paragraph, an image, a product or a user. The numbers are learned so that objects used in similar ways end up close to each other. A sparse one-of-many code for a vocabulary of 50,000 words needs 50,000 positions and says nothing about meaning, because any two words are equally far apart. A dense embedding of a few hundred positions can place "car" near "truck" and far from "lullaby".

## Where the meaning comes from

Most text embeddings rest on the distributional hypothesis, the idea that words showing up in similar contexts tend to carry related meanings. No dictionary is needed: a model that reads enough text sees that "tea" and "coffee" share neighbors such as "cup", "hot" and "drink", and it moves their vectors together. The same reasoning extends beyond language. If shoppers often buy two products in the same session, session logs play the role of sentences and products play the role of words.

## Measuring closeness

The usual score for comparing two embeddings is cosine similarity: the dot product divided by the product of the two lengths. It ranges from -1 to 1 and depends only on direction. For the illustrative vectors a = (3, 4) and b = (4, 3), the dot product is 24 and both lengths are 5, so the score is 24 / 25 = 0.96. Doubling every entry of a leaves that score unchanged, whereas the raw dot product would double to 48.

When all vectors are scaled to length 1, the three common measures agree on the ranking. The squared Euclidean distance between unit vectors equals 2 minus twice their cosine, so a cosine of 0.8 corresponds to a squared distance of 0.4. This is why many systems normalize once at indexing time and then use the cheaper dot product at query time.

## Static and contextual vectors

Early models such as word2vec (2013) and GloVe (2014) assign one fixed vector to each word. The word "bank" therefore gets a single position that blends the river sense and the finance sense. Contextual models, popularized by ELMo and BERT in 2018, compute a vector for each occurrence, so the two senses separate according to the surrounding sentence.

Retrieval systems usually need one vector for a whole passage. A simple recipe is mean pooling, which averages the token vectors. Another uses the output of one special token as the summary. Whichever recipe the model was trained with must also be used at inference time, since mixing them quietly degrades search quality.

## Practical size limits

Dimension is a cost decision as well as a quality decision. One million vectors with 768 dimensions stored as 4-byte floats occupy about 3.07 GB before any index overhead. Halving the dimension halves the memory, and in many collections the loss in quality is small enough to accept. Measure it on your own queries before committing."""

_MEDIUM_EXTRA = """## Training with contrast

Predicting the exact neighbor of a word over a full vocabulary is expensive because every step would touch every output vector. Word2vec avoids this with negative sampling: for each true pair of word and context, it draws a handful of random words and trains a binary classifier to tell the true pair from the invented ones. The original work suggested 5 to 20 random words for small corpora and 2 to 5 for very large ones.

The random words are not drawn in proportion to raw frequency. Counts are raised to the power 0.75 first, which gives rare words a better chance. In an illustrative two-word vocabulary with frequencies 0.90 and 0.10, the adjusted probabilities become roughly 0.84 and 0.16.

Modern sentence encoders use the same principle at passage level. A question and its answer form a positive pair, and the answers belonging to other questions in the batch serve as negatives. With a batch of 64 pairs, each question is compared with 1 correct answer and 63 wrong ones. A temperature, often near 0.05, controls how strongly the loss concentrates on the most confusing wrong answers. Hard negatives, meaning passages that look relevant but do not answer the question, usually teach more than random ones.

## Turning distance into affinity

Sometimes a distance has to become a score between 0 and 1. The Gaussian kernel does this with exp(-d² / (2σ²)), where d is the distance and σ sets the width of the neighborhood. With σ = 1, a distance of 1 gives 0.607, a distance of 2 gives 0.135 and a distance of 3 gives 0.011, so influence fades quickly. Visualization methods such as t-SNE use this function to describe which points are neighbors in the original space, choosing a separate σ for each point.

A two-dimensional picture of embeddings is useful for spotting clusters and mislabeled items, but it should not be read as a map with a scale. The size of a cluster and the gap between two clusters in a t-SNE plot can change with the settings.

## Searching millions of vectors

Comparing a query with every stored vector is exact and simple, and for a few tens of thousands of items it is often fast enough. Beyond that, systems switch to approximate nearest neighbor search, which gives up a small amount of recall in exchange for much lower latency.

Two index families dominate. An inverted file index groups vectors into lists around centroids and scans only the closest lists: with one million vectors, 1,000 lists and 10 lists scanned, a query examines about 10,000 candidates, or 1 percent of the data. A graph index such as HNSW links each vector to some of its neighbors and walks the graph toward the query. Graphs usually give better recall at the same speed, but they need more memory and take longer to build.

Recall at k tells you how much was lost. If exact search returns 10 items and the index finds 9 of them, recall at 10 is 0.9. Always track it next to latency, because an index can look very fast simply by missing results."""

_LARGE_EXTRA = """## Compressing vectors

Memory is often the largest bill in a vector search system, and precision is the easiest thing to cut. Storing each of 768 dimensions as an 8-bit integer instead of a 32-bit float reduces a vector from 3,072 bytes to 768 bytes. Keeping only the sign of every dimension reduces it to 96 bytes, a factor of 32, and lets the system compare vectors with fast bit operations.

Product quantization follows a different route. It cuts each vector into pieces and replaces every piece with the number of its closest representative from a learned codebook. If a 768-dimensional vector is cut into 96 pieces of 8 dimensions and each codebook has 256 entries, each piece needs a single byte and the whole vector needs 96 bytes.

Compressed search is normally paired with a second pass. The system retrieves, for instance, 100 candidates with the small codes and then reorders them using the full vectors kept on disk. The first pass protects latency and the second recovers most of the lost accuracy.

A related idea trains the model so that the first dimensions carry the most information. This approach, known as Matryoshka representation learning (2022), lets one model serve several sizes: a vector of 1,024 dimensions can be cut to 256 and normalized again without retraining.

## Subwords and unseen terms

A model with one vector per word has no answer for a word it never saw. FastText (2016) deals with this by adding character fragments to each word. With boundary marks, the three-letter fragments of "river" are "<ri", "riv", "ive", "ver" and "er>". The word vector is the sum of its fragment vectors, so a misspelling or an unusual inflection still lands near related words. The benefit is largest in languages with rich inflection.

Transformer encoders solve the same problem at the tokenizer. Rare words are split into known pieces, and the network combines them according to context. The weakness moves elsewhere: product codes, part numbers and uncommon surnames are broken into fragments with little meaning, and exact identifiers become hard to find through dense search alone.

## Combining dense and lexical search

Dense retrieval and keyword retrieval fail in different ways. Dense search finds a passage about "reducing electricity costs" for a query about "cheaper power bills", even with no shared words. Keyword search finds the passage that mentions error code E-4071, which an embedding may confuse with other codes.

A hybrid system runs both and merges the lists. Raw scores are awkward to merge because they live on different scales, so reciprocal rank fusion uses positions only. Each list contributes 1 / (60 + rank) to a document, where 60 is a customary constant. A document ranked first in one list and third in the other scores 1/61 + 1/63, about 0.0323, and beats a document that is first in only one list with 1/61, about 0.0164.

## Known failure modes

Several problems appear often enough to deserve a checklist.

Model mismatch comes first. Vectors from two different models, or from two versions of one model, do not share a coordinate system. Changing the model means embedding the entire collection again, so store the model name next to every vector.

Hubness is a high-dimensional effect in which a few vectors become neighbors of a very large share of queries. These hubs show up in results where they do not belong. Counting how often each item appears in the top 10 across a query sample reveals them.

Crowded directions are another issue. Some encoders use only a narrow cone of the space, so even unrelated texts score above 0.6. Absolute thresholds copied from another project are then meaningless. Choose the cutoff from labeled pairs produced by your own model.

Embeddings also absorb social bias. If the training text links certain jobs with one gender, the geometry reflects that link. Downstream uses such as screening applicants inherit it, so audits must include the vectors and not only the final classifier.

## Evaluating an embedding model

Public leaderboards are a starting point, not a decision. Build a small set of real queries with known relevant passages; even 100 well-chosen queries can separate candidate models. Record recall at 10, mean reciprocal rank, latency and memory in one table.

Then examine the failures by hand. If misses come from long documents, the chunking may be at fault. If they come from identifiers, add a lexical channel. If they come from specialized vocabulary, fine-tuning on a few thousand domain pairs may help. A larger model is only one of several remedies and frequently the most expensive one."""

MEDIUM = SMALL + "\n\n" + _MEDIUM_EXTRA
LARGE = MEDIUM + "\n\n" + _LARGE_EXTRA
