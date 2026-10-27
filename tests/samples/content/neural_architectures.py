"""Sample content: neural network architectures (English, PPTX)."""

TOPIC = "neural_architectures"
TITLE = "Neural Network Architectures: From Dense Layers to Transformers"
LANGUAGE = "English"

METADATA = {
    "authors": ["Example Author Four", "Example Author Five"],
    "tags": ["deep learning", "transformers", "convolutional networks"],
    "published_at": "2017-09-04",
}

BM25_ANCHOR_PHRASES = [
    "scaled dot-product attention",
    "residual connection",
    "receptive field",
    "double descent",
    "learning rate warmup",
]

SMALL = """An architecture is a decision about which numbers may interact. Dense layers let everything interact with everything, convolutions restrict interaction to a neighborhood, recurrent networks pass information along a sequence, and attention lets the data decide. Each restriction is an assumption about the problem, and a good assumption saves data and computation.

## Dense layers

A dense layer multiplies its input by a weight matrix, adds a bias and applies a nonlinear function. A network that maps 784 pixels to 128 hidden units and then to 10 classes has 784 × 128 + 128 = 100,480 parameters in the first layer and 1,290 in the second, for a total of 101,770. Without the nonlinearity, any stack of such layers would collapse into a single linear map.

The most common activation is ReLU, which returns the input when it is positive and zero otherwise. It is cheap and keeps gradients alive for positive inputs. The sigmoid has a slope of at most 0.25, so after ten sigmoid layers a gradient can be multiplied by a factor below one millionth. This is the vanishing gradient problem.

## Convolutional layers

A convolution slides a small filter across the input and reuses the same weights everywhere. A layer with 16 filters of size 3 × 3 over an RGB image has (3 × 3 × 3 + 1) × 16 = 448 parameters, no matter how large the image is. The output width follows a simple rule: (W - K + 2P) / S + 1, rounded down, with input width W, filter size K, padding P and stride S.

The receptive field is the region of the input that can influence one output unit. Two stacked 3 × 3 convolutions see a 5 × 5 region and three see 7 × 7. The stack of three uses 27 weights per pair of channels, compared with 49 for one 7 × 7 filter, and adds two extra nonlinearities along the way.

## Recurrent layers

A recurrent network reads a sequence one step at a time and carries a hidden state forward. Plain versions forget quickly, because gradients shrink over long spans. The LSTM, introduced in 1997 and refined in later years, adds a memory cell. In its usual form, three gates decide what to forget, what to store and what to reveal. The GRU, from 2014, reaches similar results on many tasks with two gates and fewer parameters.

Their weakness is speed. Step 100 cannot start before step 99 is finished, so long sequences make poor use of parallel hardware.

## Going deep safely

Simply stacking layers can make even the training error worse. A residual connection fixes this by adding the input of a block to its output, y = F(x) + x. If the best thing a block can do is nothing, it only has to push F toward zero. Residual networks, presented in 2015, made it practical to train image models with 152 layers."""

_MEDIUM_EXTRA = """## Attention

Attention lets each position gather information from every other position. In scaled dot-product attention, each token produces a query, a key and a value. The model compares a query with all keys, divides the results by the square root of the key dimension, applies a softmax and uses the resulting weights to average the values: softmax(QKᵀ / √d) V.

The division matters. With a key dimension of 64, raw dot products between random vectors have a typical size near 8, and a softmax over numbers that large tends to put nearly all its weight on one token. Dividing by 8 keeps the scores moderate. For illustrative scores of 2, 1 and 0, the softmax weights are 0.67, 0.24 and 0.09.

Several heads run in parallel, each with its own projections. A model of width 512 with 8 heads gives each head 64 dimensions, so the total cost stays close to that of one wide head. One head may track nearby words while another links a pronoun to its noun.

The cost grows with the square of the sequence length. A text of 1,000 tokens needs one million scores per head, and 2,000 tokens need four million.

## The transformer block

A transformer, proposed in 2017, stacks blocks with two parts: attention, which mixes information across positions, and a small dense network, which processes each position separately. A shortcut path and layer normalization surround both parts. Since attention has no sense of order, position information must be added, either as extra vectors or by rotating queries and keys.

Encoder models read the whole text in both directions and suit classification and search. Decoder models hide future tokens and generate text from left to right. Encoder-decoder models read one sequence and write another, which fits translation.

## Training stability

Transformers are sensitive to the first updates. A learning rate warmup starts with tiny steps and raises the rate gradually, giving normalization layers and adaptive optimizers time to collect sensible statistics. The original transformer raised the rate linearly during 4,000 steps and then decreased it in proportion to the inverse square root of the step number.

Placing normalization before each sublayer, rather than after the addition, also makes deep stacks easier to train and reduces the dependence on a carefully tuned start.

Batch normalization and layer normalization differ in what they average. The first computes statistics for each channel over the examples in the batch, so it struggles when batches are very small. The second computes them within each example, so batch size is irrelevant.

## Size and generalization

Classical advice says that test error falls and then rises as a model grows. Large networks sometimes show double descent: error rises near the point where the model can barely fit the training set, then falls again as the model becomes much larger. The effect is strongest with noisy labels and little regularization.

This does not mean that bigger is always better. Larger models cost more to train and serve, and the second decline may never beat a well-regularized smaller network on a modest dataset. Treat width and depth as settings to test within a budget."""

_LARGE_EXTRA = """## Efficient building blocks

Small devices need smaller operations. A depthwise separable convolution splits the work in two: one filter per channel looks at space, then 1 × 1 filters mix channels. Going from 64 to 128 channels with 3 × 3 filters, a standard layer uses 73,728 weights. The separable version uses 576 for the spatial step and 8,192 for mixing, 8,768 in total, which is about 8.4 times fewer.

A 1 × 1 convolution is also a cheap way to reduce channels before an expensive layer. This bottleneck pattern appears in many image networks: compress, process, expand.

Pooling and strides reduce resolution. Doing it early saves computation but discards detail, so tasks that need precise boundaries, such as segmentation, bring the detail back later. U-Net (2015) does so by linking early high-resolution maps directly to the late layers of the decoder.

## Images as sequences

A vision transformer cuts an image into patches and treats each one as a token. With an input of 224 × 224 pixels and patches of 16 × 16, there are 14 × 14 = 196 tokens. The model has weaker built-in assumptions about images than a convolutional network, so it tends to need more data or stronger augmentation. Given enough pretraining data, it matches or exceeds convolutional models.

For small datasets the convolutional assumption of locality is still a bargain. Hybrid designs begin with a few convolutions and finish with attention.

## Making generation affordable

A decoder that writes text one token at a time would recompute the same keys and values at every step. A key-value cache stores them, so each new token only computes its own. The cache saves time but consumes memory that grows with the number of layers, the number of heads and the length of the text.

Sharing keys and values among groups of query heads reduces that memory. If 32 query heads share 8 groups, the cache shrinks by a factor of 4 with a modest effect on quality. Prompts that share a long beginning can also reuse a cached prefix, which reduces both latency and cost.

Mixture-of-experts layers follow another path. The network holds many expert subnetworks but sends each token to only a few of them. With 8 equal experts and 2 active per token, just one quarter of the expert parameters take part in each step, although all of them must stay in memory.

## Regularizing networks

Dropout turns off random units during training so that the network cannot depend on any single one. A rate of 0.5 was common for wide dense layers, and rates near 0.1 are typical in transformers. At inference time every unit is active, with scaling that keeps the expected activation unchanged.

Weight decay pulls weights toward zero, label smoothing discourages extreme confidence, and early stopping ends training when validation performance stops improving. Data augmentation often helps more than any of them, because it teaches the network which changes should not matter: a flipped photo of a chair is still a chair.

## Other families

Autoencoders compress an input into a short code and reconstruct it. Large reconstruction errors can flag unusual inputs, which makes them useful for anomaly detection. Variational autoencoders (2013) learn a distribution over codes, so new samples can be generated by drawing a code at random.

Graph neural networks update each node by combining messages from its neighbors. After three rounds, a node has information from nodes up to three links away. Too many rounds make all nodes look alike, a problem called oversmoothing.

Diffusion models learn to remove noise step by step. Generation starts from pure noise and repeats the cleaning operation, commonly for tens of steps, so quality comes at the price of latency.

## Choosing in practice

Begin with the simplest network whose assumptions match the data. For tables with a few thousand rows, tree-based models are a strong reference and a neural network must earn its place. For images, take a pretrained convolutional or vision transformer model. For text, take a pretrained transformer and spend effort on data quality.

Before tuning anything, run a sanity test: a correct network should be able to memorize a batch of about ten examples. If the loss does not approach zero, the problem is probably a bug in the labels, the shapes or the loss function rather than the architecture.

Record parameter count, training time, inference latency and memory beside the accuracy of each candidate. A model that is half a point better but five times slower is rarely the right default for a service with a tight budget."""

MEDIUM = SMALL + "\n\n" + _MEDIUM_EXTRA
LARGE = MEDIUM + "\n\n" + _LARGE_EXTRA
