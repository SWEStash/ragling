# Settings

All settings are environment variables. With Docker and in development they are read from the file
`.env`, which starts as a copy of [`.env.example`](../.env.example). After a change, run
`docker compose up -d` to restart with the new values.

Lists go in one line, separated by commas, except where JSON is indicated.

**Start with these.** For a trial, the three in the [tutorial](getting-started.md) are enough.
For real use, decide also the models, the embedding model (changing it later means indexing
everything again), how [users log in](authentication.md) and the [limits](#limits).

## Models

[AI providers](providers.md) explains how to choose them.

| Setting | Default | What it does |
|---|---|---|
| `AI_SERVICE_CHAT_MODEL_PROVIDER` | `openai` | `openai`, `anthropic`, `google`, `bedrock`, `mistral` or `ollama` |
| `AI_SERVICE_API_KEY` | | The provider's key |
| `AI_SERVICE_ENDPOINT` | | Address of the provider's API. Only for Ollama and for other servers that speak OpenAI's API |
| `AI_SERVICE_REGION` | | Only for Bedrock |
| `AI_SERVICE_CHAT_DEPLOYMENT_NAME` | **required** | The model that writes the answers |
| `AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME` | the mini one | A cheaper model for routing, greetings, titles and summaries |
| `AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME` | the main one | Only used when the nano or evaluation one is not set |
| `AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME` | the mini one | Grades answers in the [evaluation](developers/evaluation.md) |
| `AI_SERVICE_CHAT_OPTIONS` | `{}` | More options for the main model, as JSON, such as `{"reasoning_effort": "low"}`. They depend on the provider |
| `AI_SERVICE_CHAT_NANO_OPTIONS` | `{}` | The same for the nano model |

## Embeddings

Changing any of these on a service with documents needs [a full
re-index](developers/indexing.md#7-changing-the-embedding-model).

| Setting | Default | What it does |
|---|---|---|
| `AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME` | **required** | The embedding model |
| `AI_SERVICE_EMBEDDING_DIMENSIONS` | `1536` | Size of its vectors. It must match the model. Above 2,000, searches cannot use an index and are slower |
| `AI_SERVICE_EMBEDDING_PROVIDER` | the chat one | To use another provider for embeddings |
| `AI_SERVICE_EMBEDDING_API_KEY`, `AI_SERVICE_EMBEDDING_ENDPOINT`, `AI_SERVICE_EMBEDDING_REGION` | the chat ones | Its connection. Taken from the chat settings only if the provider is the same |

## Access

[Authentication](authentication.md) explains which ones you need.

| Setting | Default | What it does |
|---|---|---|
| `AUTH_PROVIDER` | `shared_secret` | How the tokens of your users are checked: `shared_secret` or `oidc` |
| `ASSISTANT_JWT_SECRET` | | For `shared_secret`: the secret your backend signs with |
| `AUTH_OIDC_ISSUER` | | For `oidc`: your provider's issuer, exactly as in the tokens |
| `AUTH_OIDC_AUDIENCE` | | For `oidc`: the audience of the tokens meant for Ragling |
| `AUTH_OIDC_USER_CLAIM` | `sub` | For `oidc`: the claim that identifies the person |
| `AUTH_OIDC_JWKS_URL` | discovered | For `oidc`: where the public keys are |
| `AUTH_CONTENT_SCOPE` | | Tokens with this scope can manage documents |
| `M2M_API_KEYS` | | Keys that can manage documents, separated by commas |
| `TRUSTED_SERVICE_KEY` | | Key for a backend that identifies users itself |
| `BACKEND_CORS_ORIGINS` | none | Websites whose pages may call the API from the browser, separated by commas. `*` is not accepted |
| `OVERRIDE_AUTH_DISABLED` | `false` | Turns off all of the above. Ignored in production |

## Limits

They also cap what each user can cost you.

| Setting | Default | What it does |
|---|---|---|
| `RATE_LIMIT_ENABLED` | `true` | Turns the limits on or off |
| `RATE_LIMIT_LLM_PER_MINUTE` | `5` | Messages per user and minute |
| `RATE_LIMIT_LLM_PER_DAY` | `50` | Messages per user and day |
| `RATE_LIMIT_M2M_PER_MINUTE` | `100` | Requests per minute for each API key |
| `RATE_LIMIT_STORAGE_URI` | `memory://` | Where they are counted. Use `redis://host:6379/0` if you run more than one process |

## Assistant

| Setting | Default | What it does |
|---|---|---|
| `RAG_ASSISTANT_NAME` | `Assistant` | The name it gives itself |
| `DEFAULT_LANGUAGE` | `en` | Two-letter code of the language assumed when a text's own cannot be detected |
| `PUBLIC_CONTENT_BASE_URL` | | Documents without `public_url` link to `<this>/<external_id>` |
| `CONVERSATION_MESSAGE_WINDOW` | `20` | Messages of the conversation sent to the model. `0` sends all, which costs more |

## Indexing

| Setting | Default | What it does |
|---|---|---|
| `OCR_LANGUAGES` | `eng` | Languages of the text in scans and images, as [Tesseract codes](https://tesseract-ocr.github.io/tessdoc/Data-Files-in-different-versions.html) joined by `+`: `eng+fra`. The Docker image has `eng`, `spa`, `fra`, `deu`, `ita` and `por`. For others, build it with `docker compose up --build -d` |
| `INDEXING_SUMMARIES_ENABLED` | `true` | `false` saves one model call per document, and search finds a little less |
| `INDEXING_CHUNK_SIZE` | `256` | Size of the chunks in tokens. Existing documents change after `make reindex-all` |
| `INDEXING_CHUNK_OVERLAP` | `30` | Tokens repeated between one chunk and the next |
| `UPLOAD_DIR` | `data/uploads` | Where uploaded files are kept |
| `INDEXING_MAX_DOWNLOAD_MB` | `500` | Largest upload request, and largest file fetched from an address |
| `INDEXING_MEMORY_LIMIT_MB` | `100` | Largest web page |
| `INDEXING_MAX_DECOMPRESSED_MB` | `1024` | Largest archive once extracted |
| `INDEXING_MAX_ARCHIVE_MEMBERS` | `200` | Files in an archive |
| `INDEXING_MIN_CONTENT_CHARS` | `200` | A web page with less text than this counts as unreadable |
| `INDEXING_ALLOWED_URL_SCHEMES` | `["http","https"]` | Accepted kinds of address, as JSON |
| `INDEXING_WORKER_POLL_INTERVAL` | `5` | Seconds between looks at the queue when idle |
| `INDEXING_JOB_LEASE_MINUTES` | `120` | When a job is considered lost to a crash. Keep it above what your largest document needs |

## Search

The defaults were [measured](developers/decisions.md). Change one at a time and
[measure on your own documents](developers/evaluation.md#evaluating-on-your-own-documents).

| Setting | Default | What it does |
|---|---|---|
| `RAG_FINAL_K` | `20` | Chunks sent to the model. Fewer is cheaper; more finds more |
| `RAG_THRESHOLD_SCORE` | `0.1` | How similar in meaning, from 0 to 1, a chunk must be. A higher value misses questions asked in a language different from the documents'. It depends on the embedding model |
| `RAG_RETRIEVAL_K` | `15` | Candidates taken from each of the two searches |
| `RAG_ACTIVE_CONTEXT_MAX` | twice `RAG_FINAL_K` | Chunks kept during a conversation |
| `RAG_BM25_MIN_SCORE` | `0.0` | Minimum score in the search by words. `0` does not filter |
| `RAG_DENSE_OVERFETCH` | `3` | How many times more candidates to fetch, to make up for hidden documents |

## Database and server

| Setting | Default | What it does |
|---|---|---|
| `ENV` | `development` | `development` and `testing` show `/docs` and allow weak secrets. Anything else is production |
| `POSTGRES_HOST` | `localhost` | Docker Compose sets this and the port for you |
| `POSTGRES_PORT` | `5432` | |
| `POSTGRES_USER` | `postgres` | |
| `POSTGRES_PASSWORD` | **required** | With Docker, choose it before the first start: it is stored in the database |
| `POSTGRES_DB` | `postgres` | `ragling` in `.env.example` |
| `VECTORSTORE_COLLECTION_NAME` | `rag_documents` | Table of the vectors. Use a new one when the size of the embeddings changes |
| `API_PORT` | `8000` | Port on your computer with Docker Compose |
| `LOG_LEVEL` | `INFO` | `DEBUG` shows more. Production always uses `INFO` |

## Langfuse

Optional. [Langfuse](https://langfuse.com) records each question with its steps, cost and rating,
and can hold [the prompts](operations.md#edit-the-prompts-in-langfuse). It is on when the first three are set.

| Setting | Default | What it does |
|---|---|---|
| `LANGFUSE_PUBLIC_KEY` | | |
| `LANGFUSE_SECRET_KEY` | | |
| `LANGFUSE_HOST` | | Such as `https://cloud.langfuse.com` |
| `LANGFUSE_TRACING_ENVIRONMENT` | the value of `ENV` | Labels the traces and chooses the version of the prompts |
| `RAG_ROUTER_PROMPT_NAME` | `rag-router` | Name of the router's prompt |
| `RAG_BASE_PROMPT_NAME` | `rag-base` | Name of the prompt with the role and rules |
| `RAG_CONTEXT_PROMPT_NAME` | `rag-generate` | Name of the prompt that writes answers. It must ask for [citations](operations.md#edit-the-prompts-in-langfuse), or answers will have no sources |
