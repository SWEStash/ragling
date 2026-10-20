"""
Shared anchor phrases that appear verbatim in multiple content modules,
enabling cross-topic multi-document retrieval tests.

Each phrase appears in exactly the two listed topic modules and in no other.
"""

SHARED_TERMS: dict[str, dict] = {
    "descenso_de_gradiente": {
        "phrase": "descenso de gradiente",
        "topics": ["gradient_descent", "transfer_learning"],
        "cross_question": "cross_01",
    },
    "learning_rate_warmup": {
        "phrase": "learning rate warmup",
        "topics": ["gradient_descent", "neural_architectures"],
        "cross_question": "cross_02",
    },
    "gaussian_kernel": {
        "phrase": "Gaussian kernel",
        "topics": ["embeddings", "feature_engineering"],
        "cross_question": "cross_03",
    },
    "cosine_similarity": {
        "phrase": "cosine similarity",
        "topics": ["embeddings", "mlops_lifecycle"],
        "cross_question": "cross_04",
    },
    "nested_cross_validation": {
        "phrase": "nested cross-validation",
        "topics": ["model_evaluation", "bias_variance"],
        "cross_question": "cross_05",
    },
    "target_encoding": {
        "phrase": "target encoding",
        "topics": ["feature_engineering", "ensemble_methods"],
        "cross_question": "cross_06",
    },
    "bootstrap_resampling": {
        "phrase": "bootstrap resampling",
        "topics": ["model_evaluation", "ensemble_methods"],
        "cross_question": "cross_07",
    },
    "training_serving_skew": {
        "phrase": "training-serving skew",
        "topics": ["feature_engineering", "mlops_lifecycle"],
        "cross_question": "cross_08",
    },
    "double_descent": {
        "phrase": "double descent",
        "topics": ["neural_architectures", "bias_variance"],
        "cross_question": "cross_09",
    },
    "out_of_bag_error": {
        "phrase": "out-of-bag error",
        "topics": ["ensemble_methods", "bias_variance"],
        "cross_question": "cross_10",
    },
}
