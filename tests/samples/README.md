# tests/samples: RAG Indexing Test Corpus

A self-contained corpus to verify that every file format supported by the indexing
service loads, chunks and indexes correctly. It covers nine topics in machine learning
and data science. Two topics are written in Spanish and seven in English, so both
full-text search configurations are exercised.

All texts were written for this project and are released under the repository's MIT
license. Author names are fictional, and the small numeric examples are illustrative.

## Directory layout

```
tests/samples/
├── generate.py          # Produces the 27 files in generated/
├── _verify.py           # Checks modules, questions and generated files
├── questions.json       # 100 question definitions (BM25 + RAG + cross-topic)
├── content/
│   ├── __init__.py      # SHARED_TERMS (phrases shared by two topics)
│   └── <topic>.py       # One module per topic
└── generated/           # Output of generate.py
```

| Format | Topic | Language | Extra attributes |
|--------|-------|----------|------------------|
| PDF | `embeddings` | English | |
| DOCX | `model_evaluation` | English | |
| PPTX | `neural_architectures` | English | |
| XLSX | `feature_engineering` | English | `TABLES` |
| HTML | `gradient_descent` | Spanish | `HTML_TEMPLATE` |
| TXT | `transfer_learning` | Spanish | |
| MD | `mlops_lifecycle` | English | `MARKDOWN_*` |
| PNG | `bias_variance` | English | `MARKDOWN_*` |
| ZIP | `ensemble_methods` | English | `MARKDOWN_*` |

Each topic has three files: `<topic>_{small,medium,large}.<ext>`.

## Generating and verifying

```bash
uv sync --group dev
uv run python tests/samples/generate.py
uv run python tests/samples/_verify.py
```

`_verify.py` confirms that:

- every module follows the contract below;
- each shared term appears in its two topics and in no other;
- `questions.json` has 100 unique questions that match the modules;
- the 27 files open and contain the text of their module (PNG files are only opened,
  because reading them needs OCR).

## Module contract

```python
TOPIC: str                      # slug, equal to the module name
TITLE: str
METADATA: dict                  # authors (list), tags (list), published_at (ISO date)
BM25_ANCHOR_PHRASES: list[str]  # 5 phrases, verbatim in MEDIUM
SMALL: str                      # about 500 words
MEDIUM: str                     # about 1000 words
LARGE: str                      # about 2000 words
```

The sizes are nested: `MEDIUM` extends `SMALL`, and `LARGE` extends `MEDIUM`. Index only
one size per topic when near-duplicate passages would distort a retrieval test.

Format-specific extras:

- `TABLES`: `{size: {sheet name: rows}}`. The `Notes` sheet carries the prose.
- `HTML_TEMPLATE`: format string with `{title}` and `{body}`.
- `MARKDOWN_SMALL`, `MARKDOWN_MEDIUM`, `MARKDOWN_LARGE`: Markdown variants. In the ZIP
  topic, this is a quick reference stored next to the plain-text file.

## Questions (`questions.json`)

| Category | Count | Purpose |
|----------|-------|---------|
| BM25 | 45 (5 per topic) | Exact-phrase retrieval; each question contains its anchor |
| RAG | 45 (5 per topic) | Semantic retrieval with paraphrased wording |
| Cross-topic | 10 | Retrieval and reranking across two documents |

Questions use the language of their source document. `expected_source_file` names the
medium file, which contains every anchor phrase.

### Shared terms

| Phrase | Topics |
|--------|--------|
| `descenso de gradiente` | gradient_descent, transfer_learning |
| `learning rate warmup` | gradient_descent, neural_architectures |
| `Gaussian kernel` | embeddings, feature_engineering |
| `cosine similarity` | embeddings, mlops_lifecycle |
| `nested cross-validation` | model_evaluation, bias_variance |
| `target encoding` | feature_engineering, ensemble_methods |
| `bootstrap resampling` | model_evaluation, ensemble_methods |
| `training-serving skew` | feature_engineering, mlops_lifecycle |
| `double descent` | neural_architectures, bias_variance |
| `out-of-bag error` | ensemble_methods, bias_variance |

## Adding a topic

1. Create `content/<topic>.py` following the module contract.
2. Add a builder to `generate.py` and register it in `_GENERATORS`.
3. Add the topic to `FORMATS` in `_verify.py`.
4. Add 5 BM25 and 5 RAG questions to `questions.json`, and update `SHARED_TERMS` if
   cross-topic questions are needed. `_verify.py` expects 100 questions, so adjust that
   total too.
5. Run `generate.py` and `_verify.py`.

## Font

PDF and PNG generation use DejaVu Sans, which has a free license. The script looks in the
usual system folders and then in matplotlib's bundled fonts. If it is missing, install it
(for example, `fonts-dejavu-core` on Debian or Ubuntu).
