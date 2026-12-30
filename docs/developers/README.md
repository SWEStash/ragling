# Working on Ragling

What you need to change the code: setup, a map, how changes are made and the tests. To use Ragling, see
the [user guide](../README.md).

## Setup

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/), Docker for the database, and
Tesseract to read PDFs and images (`sudo apt-get install tesseract-ocr` on Debian and Ubuntu).

```bash
git clone https://github.com/SWEStash/ragling.git && cd ragling
make setup         # installs the dependencies
make test-unit     # needs nothing else
```

That is enough for many changes. To run the service from the code:

```bash
docker run -d --name ragling-db -p 127.0.0.1:5432:5432 \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=ragling pgvector/pgvector:pg18
cp .env.example .env        # set AI_SERVICE_API_KEY, M2M_API_KEYS and OVERRIDE_AUTH_DISABLED
uv run alembic upgrade head
make dev                    # http://localhost:8000/docs, restarts when you save
```

The first PDF or image you index downloads the models that read them. `make help` lists the other
commands. **The ones called `seed-*`, `generate-*-data`, `run-e2e`, `run-eval*`, `run-benchmark-*`
and `measure-cost` call your AI provider and cost money.**

## The big picture

One Python process serves the API and indexes documents in the background. PostgreSQL does
everything else: data, vectors, keyword search, the job queue and conversations.

```mermaid
flowchart TB
  web[Website or app] -- user token --> api
  bot[Trusted backend] -- service key --> api
  loader[Script that<br>manages documents] -- API key --> api
  subgraph ragling[Ragling process]
    api[API<br>FastAPI] --> chat[Conversation graph<br>LangGraph]
    worker[Indexing worker]
  end
  api -- jobs --> db[(PostgreSQL<br>pgvector)]
  worker --> db
  chat --> db
  api --> files[(Uploads)] --> worker
  chat --> ai[AI provider]
  worker --> ai
  chat -.-> langfuse[Langfuse<br>optional]
  api -.-> redis[(Redis<br>optional)]
```

## Map of the code

| Where | What |
|---|---|
| `rag_api/main.py` | The application, its headers and its log |
| `rag_api/config.py` | Every setting |
| `rag_api/dependencies.py` | Startup, who is calling, limits, and what each endpoint receives |
| `rag_api/routers/` | The endpoints |
| `rag_api/models/` | Database tables (`db.py`) and the shapes of requests and answers |
| `rag_api/services/chat.py` | The conversation graph, its prompts and the search |
| `rag_api/services/citations.py` | Turns the model's citations into `[1]` |
| `rag_api/services/indexing.py` | The queue and everything from file to chunks |
| `rag_api/services/documents.py`, `storage.py` | Submitted documents and their files |
| `rag_api/services/ai.py` | The only place where models are created |
| `rag_api/services/languages.py` | Languages of the keyword search, and the fixed replies |
| `rag_api/providers/` | One module per AI provider |
| `rag_api/auth/` | One module per way of checking tokens |
| `alembic/versions/` | Changes to the database, in order |
| `scripts/` | Maintenance, evaluation and documentation tools |
| `tests/` | [Tests](#tests), sample documents and the benchmark |

Follow a question from `routers/responses.py` to `services/chat.py`, and a document from
`routers/documents.py` to `services/documents.py`, the queue and `services/indexing.py`. The
[architecture](architecture.md) and [indexing](indexing.md) pages explain each step.

## Common changes

| To | Do |
|---|---|
| Add a provider, a login method, a language or a file type | See [extending](extending.md) |
| Add a setting | Add it to `Settings` in `config.py`, to `.env.example` and to [the settings page](../configuration.md). A test compares them |
| Change an endpoint | Run `make api-docs` afterwards, to update [the API page](../api.md). A test checks it |
| Change a table | Edit `models/db.py`, then `uv run alembic revision --autogenerate -m "what changes"`, and read what it wrote |
| Change a prompt | Update it in `services/chat.py` and in Langfuse if you use it. [Measure before and after](evaluation.md) |
| Change how search works | [Measure before and after](evaluation.md#benchmark), and write the result in [decisions](decisions.md) |

To try your changes in Docker, `docker compose up --build -d` builds the image from your folder.

Before opening a pull request, read
[CONTRIBUTING.md](https://github.com/SWEStash/ragling/blob/main/CONTRIBUTING.md).

## Tests

| Marker | Needs | Run with |
|---|---|---|
| `unit` | Nothing | `make test-unit` |
| `integration` | PostgreSQL with pgvector | `make test-integration` |
| `e2e` | The above and an AI provider | `make seed-e2e-db && make run-e2e` |
| `evaluation` | The above and generated datasets | see [evaluation](evaluation.md) |

CI runs the first two on every pull request. The other two cost money and depend on a live
service, so they are run by hand.

### Setting up the tests

A fresh clone runs the unit tests with no configuration: when there is no `.env`,
`tests/conftest.py` loads the dummy values in `tests/.env.test`.

Integration tests use the database and the `.env` from the [setup](#setup). Give them a database of
their own in the same container, because they remove what they create but they do commit:

```bash
docker exec ragling-db createdb -U postgres ragling_test
export POSTGRES_DB=ragling_test    # wins over .env, in this terminal only
uv run alembic upgrade head
make test-integration
```

### What each level covers

**Unit.** Importing the app creates database engines and AI clients, so tests replace those
through the fixtures in `tests/conftest.py`: `mock_chat_model`, `mock_router_model`,
`mock_embedding_model`, `mock_db_session_factory`, and `async_client` for the HTTP API.
Import app modules inside the test or fixture, after the replacements are in place.

**Integration.** Only the AI models are replaced.

| File | Covers |
|---|---|
| `test_documents_api.py` | Submitting, replacing, hiding and deleting documents; the queue, crashes and races; keyword search over what was indexed |
| `test_hybrid_search_db.py` | Keyword search and rank fusion on the sample documents |
| `test_graph_flows.py` | Every path through the conversation graph |
| `test_api_graph.py`, `test_memory.py`, `test_feedback_integration.py` | The HTTP API over a real graph |
| `test_vector_store.py`, `test_db_models.py`, `test_langfuse.py` | Vector index, tables and tracing |

`tests/fixtures/sample_documents.py` has 25 short documents in Spanish and English with
fixed fake embeddings, so similarity results are repeatable.

**End to end.** Real models against the `rag_e2e` collection. Assertions are loose, because
model output varies.

**Benchmark.** Compares search and answer settings on 80 harder documents. It is a set of
scripts, not tests: see [evaluation](evaluation.md#benchmark).

### Writing tests

- Give rows created by integration tests a unique prefix and delete them by that prefix.
  Never truncate a table.
- Do not import vendor AI packages outside `rag_api/providers/`.

## Releases

[Release Please](https://github.com/googleapis/release-please) keeps a pull request open with the next
version, which it writes in `pyproject.toml`, `uv.lock` and `compose.yaml`, and with the changelog.
To release:

1. Read its changelog. If an upgrade needs something, such as indexing again, say so at the top.
2. Merge it. That creates the tag and the release, and publishes the image in about 5 minutes.

Before 1.0, a breaking change or a feature raises the second number, and a fix the third. A trial image of
`main` comes from running the *Image* workflow by hand.

When the `Dockerfile`, the dependencies or the migrations change, the *Image test* workflow builds the
image and starts it on Intel and ARM, without publishing it.

## This documentation

The pages in `docs/` are the only source. GitHub shows them as they are, and
[the website](https://swestash.github.io/ragling/docs/) is built from them. Its front page is in
`website/`, with answers recorded from the example handbook:

```bash
make docs         # builds it in site/ and checks every link
make docs-serve   # shows it at http://localhost:8001
```

- Add new pages to the list in `docs/README.md` and to `nav` in `zensical.toml`.
- Leave an empty line before a list, and indent four spaces inside one. The website needs it.
- Diagrams are written in [Mermaid](https://mermaid.js.org), which GitHub and the website draw.
