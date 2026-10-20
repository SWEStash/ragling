"""
Sample documents for pgvector integration tests.

25 short, original texts about machine learning (17 in English, 8 in Spanish).
Each document includes page_content, metadata, and a pre-computed fake embedding
(1536-dim, deterministic per document, so vector-similarity results are
reproducible across test runs).

Embedding strategy: each document gets a unique unit vector derived from its ID.
Documents in the same category share a directional bias, so similarity queries
return topically coherent results.
"""

import hashlib
import math
import uuid

from langchain_core.documents import Document

# Fixed namespace for deterministic test UUIDs. Vector store IDs (langchain_id)
# must be valid UUIDs, while the readable document ID stays in the metadata.
_TEST_NAMESPACE = uuid.UUID("99999999-0000-0000-0000-000000000000")


def chunk_id_for(name: str) -> str:
    """Return a deterministic UUID string for a test document name (e.g. 'doc-001')."""
    return str(uuid.uuid5(_TEST_NAMESPACE, name))


# ── Embedding dimensions (text-embedding-3-small) ──────────────────────────
EMBEDDING_DIM = 1536
_BIASED_DIMS = 256


def _make_embedding(seed: str, category_offset: int = 0) -> list[float]:
    """
    Generate a deterministic, L2-normalised embedding from a seed string.

    Documents in the same category share a bias in the first 256 dimensions
    so that cosine similarity clusters them together.
    """
    digest = hashlib.sha256(seed.encode()).digest()
    raw = [digest[i % len(digest)] / 255.0 - 0.5 for i in range(EMBEDDING_DIM)]
    for i in range(_BIASED_DIMS):
        raw[i] += category_offset * 0.3
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


# ── Category offsets (keep nearby categories numerically close) ─────────────
_CAT = {
    "neural_networks": 1,
    "kernel_methods": 2,
    "classical_methods": 3,
    "optimizers": 4,
    "evaluation": 5,
    "data_preparation": 6,
}

# ── Documents ───────────────────────────────────────────────────────────────
# "document_id" mirrors "source_id": it is the key stored in the vector table.

SAMPLE_DOCUMENTS: list[dict] = [
    # ── neural_networks (6 docs) ──
    {
        "page_content": (
            "El perceptrón combina sus entradas con pesos, suma un sesgo y aplica un "
            "umbral. Solo puede separar clases que se dividen con una recta o un "
            "hiperplano."
        ),
        "metadata": {
            "source_id": "doc-001",
            "document_id": "doc-001",
            "source_url": "https://example.org/redes-neuronales/perceptron",
            "title": "El perceptrón",
            "authors": ["José Núñez Example"],
            "tags": ["neural networks", "historia"],
            "published_at": "2021-03-15",
            "category": "neural_networks",
        },
    },
    {
        "page_content": (
            "Softmax turns a vector of scores into positive probabilities that add up "
            "to one. It is used in the last layer of a classifier with several "
            "classes."
        ),
        "metadata": {
            "source_id": "doc-002",
            "document_id": "doc-002",
            "source_url": "https://example.org/neural-networks/softmax",
            "title": "The softmax function",
            "authors": ["Example Author One"],
            "tags": ["neural networks", "classification"],
            "published_at": "2021-03-16",
            "category": "neural_networks",
        },
    },
    {
        "page_content": (
            "The ReLU activation lets positive values through and sets negative ones "
            "to zero. It is cheap to compute and reduces vanishing signals in deep "
            "networks."
        ),
        "metadata": {
            "source_id": "doc-003",
            "document_id": "doc-003",
            "source_url": "https://example.org/neural-networks/relu",
            "title": "The ReLU activation",
            "authors": ["Example Author One"],
            "tags": ["neural networks", "activations"],
            "published_at": "2021-04-01",
            "category": "neural_networks",
        },
    },
    {
        "page_content": (
            "Dropout switches off random units during training so that a network does "
            "not rely on any single one. At inference time all units stay active."
        ),
        "metadata": {
            "source_id": "doc-004",
            "document_id": "doc-004",
            "source_url": "https://example.org/neural-networks/dropout",
            "title": "Dropout",
            "authors": ["Example Author Two"],
            "tags": ["neural networks", "regularization"],
            "published_at": "2021-04-05",
            "category": "neural_networks",
        },
    },
    {
        "page_content": (
            "A convolutional network reuses the same filter over the whole image. It "
            "therefore needs fewer parameters than a dense layer and detects a "
            "pattern in any position."
        ),
        "metadata": {
            "source_id": "doc-005",
            "document_id": "doc-005",
            "source_url": "https://example.org/neural-networks/convolution",
            "title": "Convolutional networks",
            "authors": ["Example Author Two", "José Núñez Example"],
            "tags": ["neural networks", "vision"],
            "published_at": "2021-04-10",
            "category": "neural_networks",
        },
    },
    {
        "page_content": (
            "Attention compares a query with every key and uses the resulting weights "
            "to average the values. Its cost grows with the square of the sequence "
            "length."
        ),
        "metadata": {
            "source_id": "doc-006",
            "document_id": "doc-006",
            "source_url": "https://example.org/neural-networks/attention",
            "title": "The attention mechanism",
            "authors": ["Example Author Three"],
            "tags": ["neural networks", "transformers"],
            "published_at": "2021-04-12",
            "category": "neural_networks",
        },
    },
    # ── kernel_methods (5 docs) ──
    {
        "page_content": (
            "El kernel gaussiano mide la semejanza entre dos puntos y decae con el "
            "cuadrado de la distancia. Un ancho pequeño produce fronteras muy "
            "irregulares."
        ),
        "metadata": {
            "source_id": "doc-007",
            "document_id": "doc-007",
            "source_url": "https://example.org/kernel/kernel-gaussiano",
            "title": "El kernel gaussiano",
            "authors": ["Example Author Four"],
            "tags": ["kernel", "similitud"],
            "published_at": "2022-05-01",
            "category": "kernel_methods",
        },
    },
    {
        "page_content": (
            "El kernel lineal es el producto punto de dos vectores. Suele bastar en "
            "clasificación de textos, donde hay miles de columnas y pocas filas."
        ),
        "metadata": {
            "source_id": "doc-008",
            "document_id": "doc-008",
            "source_url": "https://example.org/kernel/kernel-lineal",
            "title": "El kernel lineal",
            "authors": ["Example Author Four"],
            "tags": ["kernel", "texto"],
            "published_at": "2022-05-05",
            "category": "kernel_methods",
        },
    },
    {
        "page_content": (
            "A support vector machine looks for the boundary with the widest margin. "
            "Only the points close to that boundary determine the solution."
        ),
        "metadata": {
            "source_id": "doc-009",
            "document_id": "doc-009",
            "source_url": "https://example.org/methods/support-vector-machines",
            "title": "Support vector machines",
            "authors": ["José Núñez Example"],
            "tags": ["margin", "classification"],
            "published_at": "2022-05-10",
            "category": "kernel_methods",
        },
    },
    {
        "page_content": (
            "A Gaussian process returns a prediction together with its uncertainty. "
            "Exact training needs time that grows with the cube of the number of "
            "rows."
        ),
        "metadata": {
            "source_id": "doc-010",
            "document_id": "doc-010",
            "source_url": "https://example.org/methods/gaussian-processes",
            "title": "Gaussian processes",
            "authors": ["Example Author Five"],
            "tags": ["uncertainty", "regression"],
            "published_at": "2022-05-15",
            "category": "kernel_methods",
        },
    },
    {
        "page_content": (
            "Local regression fits a simple model around each point and gives more "
            "weight to close neighbors. The width of the window controls how smooth "
            "the result is."
        ),
        "metadata": {
            "source_id": "doc-011",
            "document_id": "doc-011",
            "source_url": "https://example.org/methods/local-regression",
            "title": "Local regression",
            "authors": ["Example Author Five"],
            "tags": ["regression", "smoothing"],
            "published_at": "2022-05-20",
            "category": "kernel_methods",
        },
    },
    # ── classical_methods (5 docs) ──
    {
        "page_content": (
            "A decision tree splits the data with questions about one column at a "
            "time. It is easy to explain, but it changes a lot when a few rows "
            "change."
        ),
        "metadata": {
            "source_id": "doc-012",
            "document_id": "doc-012",
            "source_url": "https://example.org/methods/decision-trees",
            "title": "Decision trees",
            "authors": ["Example Author Six"],
            "tags": ["trees", "interpretability"],
            "published_at": "2020-06-01",
            "category": "classical_methods",
        },
    },
    {
        "page_content": (
            "The k-means algorithm assigns each point to the closest center and then "
            "recomputes the centers. The number of groups has to be chosen "
            "beforehand."
        ),
        "metadata": {
            "source_id": "doc-013",
            "document_id": "doc-013",
            "source_url": "https://example.org/methods/k-means",
            "title": "Clustering with k-means",
            "authors": ["Example Author Six"],
            "tags": ["clustering", "unsupervised"],
            "published_at": "2020-06-05",
            "category": "classical_methods",
        },
    },
    {
        "page_content": (
            "Logistic regression passes a weighted sum through a sigmoid to obtain a "
            "probability. Each coefficient shifts the log-odds of the positive class."
        ),
        "metadata": {
            "source_id": "doc-014",
            "document_id": "doc-014",
            "source_url": "https://example.org/methods/logistic-regression",
            "title": "Logistic regression",
            "authors": ["Example Author Seven"],
            "tags": ["classification", "linear models"],
            "published_at": "2020-06-10",
            "category": "classical_methods",
        },
    },
    {
        "page_content": (
            "A naive Bayes classifier assumes that columns are independent within "
            "each class. The assumption rarely holds, yet it works well for filtering "
            "spam."
        ),
        "metadata": {
            "source_id": "doc-015",
            "document_id": "doc-015",
            "source_url": "https://example.org/methods/naive-bayes",
            "title": "Naive Bayes",
            "authors": ["Example Author Seven"],
            "tags": ["probability", "text"],
            "published_at": "2020-06-15",
            "category": "classical_methods",
        },
    },
    {
        "page_content": (
            "Principal component analysis finds uncorrelated directions ordered by "
            "variance. Columns should be standardized first when their units differ."
        ),
        "metadata": {
            "source_id": "doc-016",
            "document_id": "doc-016",
            "source_url": "https://example.org/methods/principal-components",
            "title": "Principal component analysis",
            "authors": ["Example Author Eight"],
            "tags": ["dimensionality reduction", "unsupervised"],
            "published_at": "2020-06-20",
            "category": "classical_methods",
        },
    },
    # ── optimizers (4 docs) ──
    {
        "page_content": (
            "El optimizador Adam combina el momento con una escala propia para cada "
            "parámetro. Sus coeficientes habituales son 0,9 y 0,999."
        ),
        "metadata": {
            "source_id": "doc-017",
            "document_id": "doc-017",
            "source_url": "https://example.org/optimizadores/adam",
            "title": "El optimizador Adam",
            "authors": ["Example Author Nine"],
            "tags": ["optimizador", "entrenamiento"],
            "published_at": "2023-07-01",
            "category": "optimizers",
        },
    },
    {
        "page_content": (
            "El gradiente se estima con un grupo pequeño de ejemplos y los parámetros "
            "avanzan en sentido contrario. El ruido de la estimación disminuye con "
            "lotes más grandes."
        ),
        "metadata": {
            "source_id": "doc-018",
            "document_id": "doc-018",
            "source_url": "https://example.org/optimizadores/sgd",
            "title": "Descenso de gradiente estocástico",
            "authors": ["Example Author Nine"],
            "tags": ["gradiente", "entrenamiento"],
            "published_at": "2023-07-05",
            "category": "optimizers",
        },
    },
    {
        "page_content": (
            "A schedule changes the learning rate during training. A common plan "
            "rises linearly at first and then decays along half a cosine wave."
        ),
        "metadata": {
            "source_id": "doc-019",
            "document_id": "doc-019",
            "source_url": "https://example.org/optimizers/learning-rate-schedule",
            "title": "Learning rate schedules",
            "authors": ["Example Author Ten"],
            "tags": ["learning rate", "training"],
            "published_at": "2023-07-10",
            "category": "optimizers",
        },
    },
    {
        "page_content": (
            "El recorte limita la norma del gradiente sin cambiar su dirección. Evita "
            "que un lote atípico arruine el entrenamiento de una red recurrente."
        ),
        "metadata": {
            "source_id": "doc-020",
            "document_id": "doc-020",
            "source_url": "https://example.org/gradiente/recorte",
            "title": "Recorte del gradiente",
            "authors": ["Example Author Ten"],
            "tags": ["gradiente", "estabilidad"],
            "published_at": "2023-07-15",
            "category": "optimizers",
        },
    },
    # ── evaluation (3 docs) ──
    {
        "page_content": (
            "La validación cruzada reparte los datos en varias partes y deja una "
            "distinta fuera en cada ronda. Con cinco partes, cada modelo entrena con "
            "el 80 % de las filas."
        ),
        "metadata": {
            "source_id": "doc-021",
            "document_id": "doc-021",
            "source_url": "https://example.org/evaluacion/validacion-cruzada",
            "title": "Validación cruzada",
            "authors": ["José Núñez Example"],
            "tags": ["evaluación", "validación"],
            "published_at": "2019-08-01",
            "category": "evaluation",
        },
    },
    {
        "page_content": (
            "Precision is the share of alerts that are correct, and recall the share "
            "of real cases that are detected. Raising the threshold usually improves "
            "the first and worsens the second."
        ),
        "metadata": {
            "source_id": "doc-022",
            "document_id": "doc-022",
            "source_url": "https://example.org/evaluation/precision-and-recall",
            "title": "Precision and recall",
            "authors": ["Example Author Eleven"],
            "tags": ["evaluation", "metrics"],
            "published_at": "2019-08-05",
            "category": "evaluation",
        },
    },
    {
        "page_content": (
            "The area under the ROC curve is the chance that a random positive case "
            "scores above a random negative one. A value of 0.5 means random "
            "ordering."
        ),
        "metadata": {
            "source_id": "doc-023",
            "document_id": "doc-023",
            "source_url": "https://example.org/evaluation/roc-auc",
            "title": "Area under the ROC curve",
            "authors": ["Example Author Eleven"],
            "tags": ["evaluation", "metrics"],
            "published_at": "2019-08-10",
            "category": "evaluation",
        },
    },
    # ── data_preparation (2 docs) ──
    {
        "page_content": (
            "Un valor faltante puede ser informativo. Conviene completar la columna "
            "con la mediana del entrenamiento y agregar un indicador de ausencia."
        ),
        "metadata": {
            "source_id": "doc-024",
            "document_id": "doc-024",
            "source_url": "https://example.org/datos/valores-faltantes",
            "title": "Valores faltantes",
            "authors": ["Example Author Twelve"],
            "tags": ["datos", "preparación"],
            "published_at": "2018-09-01",
            "category": "data_preparation",
        },
    },
    {
        "page_content": (
            "Leakage occurs when training uses information that will not exist at "
            "prediction time. Fitting a scaler on all rows before splitting is a "
            "frequent cause."
        ),
        "metadata": {
            "source_id": "doc-025",
            "document_id": "doc-025",
            "source_url": "https://example.org/data/data-leakage",
            "title": "Data leakage",
            "authors": ["Example Author Twelve"],
            "tags": ["data", "validation"],
            "published_at": "2018-09-05",
            "category": "data_preparation",
        },
    },
]


SPANISH_IDS = {f"doc-{n:03d}" for n in (1, 7, 8, 17, 18, 20, 21, 24)}


def _to_document(data: dict) -> Document:
    return Document(page_content=data["page_content"], metadata=data["metadata"])


def get_sample_documents() -> list[Document]:
    """Return all sample documents as LangChain Document objects."""
    return [_to_document(d) for d in SAMPLE_DOCUMENTS]


def get_sample_embeddings() -> list[list[float]]:
    """Return pre-computed embeddings, in the same order as get_sample_documents()."""
    return [
        _make_embedding(
            seed=d["metadata"]["source_id"],
            category_offset=_CAT[d["metadata"]["category"]],
        )
        for d in SAMPLE_DOCUMENTS
    ]


def get_documents_by_category(category: str) -> list[Document]:
    """Filter sample documents by category."""
    return [
        _to_document(d)
        for d in SAMPLE_DOCUMENTS
        if d["metadata"]["category"] == category
    ]


async def seed_vector_store(vector_store) -> list[str]:
    """
    Insert all sample documents into a real, already initialised PGVectorStore.

    IDs are deterministic UUIDs derived with chunk_id_for(), because the test table
    uses a UUID primary key (langchain_id column).
    """
    ids = [chunk_id_for(d["metadata"]["source_id"]) for d in SAMPLE_DOCUMENTS]
    await vector_store.aadd_documents(get_sample_documents(), ids=ids)
    return ids


async def seed_document_chunks(db_session, document_source_id) -> list[str]:
    """
    Insert a DocumentChunk row for each of the 25 sample documents.

    The chunk ID matches the langchain_id used in seed_vector_store(), so the JOIN
    between the vector table and document_chunks works for hybrid BM25 search.
    Each row is indexed in the language of its text.

    Returns the list of inserted chunk IDs.
    """
    from sqlalchemy import text

    chunk_ids = []
    for idx, doc_data in enumerate(SAMPLE_DOCUMENTS):
        source_id = doc_data["metadata"]["source_id"]
        chunk_id = chunk_id_for(source_id)
        await db_session.execute(
            text(
                "INSERT INTO document_chunks "
                "(id, document_source_id, chunk_index, content_tsv) "
                "VALUES (:id, :sid, :idx, "
                "to_tsvector(CAST(:config AS regconfig), unaccent(:content)))"
            ).bindparams(
                id=chunk_id,
                sid=document_source_id,
                idx=idx,
                config="spanish" if source_id in SPANISH_IDS else "english",
                content=doc_data["page_content"],
            )
        )
        chunk_ids.append(chunk_id)
    return chunk_ids
