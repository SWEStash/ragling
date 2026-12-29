# AI providers

| Provider | `AI_SERVICE_CHAT_MODEL_PROVIDER` | Install | Embeddings |
|---|---|---|---|
| OpenAI, and any server with its API | `openai` | included | yes |
| Anthropic | `anthropic` | `uv sync --extra anthropic` | no |
| Google Gemini | `google` | `uv sync --extra google` | yes |
| Amazon Bedrock | `bedrock` | `uv sync --extra bedrock` | yes |
| Mistral | `mistral` | `uv sync --extra mistral` | yes |
| Ollama (local) | `ollama` | `uv sync --extra ollama` | yes |

With Docker, name the ones you need in `EXTRAS`, in `.env`, and build with `docker compose up
--build -d`. The commands in the table are for running it without Docker.

## Settings for each provider

`.env.example` comes ready for OpenAI: it only needs the key. For another provider, replace the
lines with these names in your `.env`, and add the ones that are missing. Everything else is the
same for all. The model names were current in December 2026.

**Google Gemini:**

```bash
EXTRAS=google
AI_SERVICE_CHAT_MODEL_PROVIDER=google
AI_SERVICE_API_KEY=your-key
AI_SERVICE_CHAT_DEPLOYMENT_NAME=gemini-3.5-flash-lite
AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME=gemini-embedding-2
AI_SERVICE_EMBEDDING_DIMENSIONS=1536
```

**Mistral:**

```bash
EXTRAS=mistral
AI_SERVICE_CHAT_MODEL_PROVIDER=mistral
AI_SERVICE_API_KEY=your-key
AI_SERVICE_CHAT_DEPLOYMENT_NAME=mistral-small-latest
AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME=mistral-embed
AI_SERVICE_EMBEDDING_DIMENSIONS=1024
```

**Anthropic** has no embeddings, so they come from another provider. Here, OpenAI:

```bash
EXTRAS=anthropic
AI_SERVICE_CHAT_MODEL_PROVIDER=anthropic
AI_SERVICE_API_KEY=your-anthropic-key
AI_SERVICE_CHAT_DEPLOYMENT_NAME=claude-haiku-5-5
AI_SERVICE_EMBEDDING_PROVIDER=openai
AI_SERVICE_EMBEDDING_API_KEY=your-openai-key
AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME=text-embedding-3-small
```

**Amazon Bedrock** uses your AWS credentials and not an API key. Choose a chat model that your
account can use in that region:

```bash
EXTRAS=bedrock
AI_SERVICE_CHAT_MODEL_PROVIDER=bedrock
AI_SERVICE_REGION=us-east-1
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AI_SERVICE_CHAT_DEPLOYMENT_NAME=...
AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME=amazon.titan-embed-text-v2:0
AI_SERVICE_EMBEDDING_DIMENSIONS=1024
```

**Any server with OpenAI's API**, such as OpenRouter, vLLM or LM Studio: keep `openai` as the
provider, and set its address in `AI_SERVICE_ENDPOINT` and its own model names.

**Local models** are [below](#local-models-with-ollama).

`RAG_THRESHOLD_SCORE` was [chosen for OpenAI's
embeddings](developers/decisions.md#7-lower-limit-of-similarity-01). With others, check that
questions your documents answer are answered.

## Choosing models

You choose two chat models and an embedding model, by the names your provider gives them:

```bash
AI_SERVICE_CHAT_DEPLOYMENT_NAME=...        # writes the answers
AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME=...   # routing, titles and summaries. Optional
AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME=...
```

- **For answers**, a small current model is enough: the work is mostly reading and quoting.
- **For the small jobs**, use the cheapest one your provider has. If you leave it empty, the main
  one does everything.
- **For embeddings**, choose one that handles your languages. Changing it later means
  [indexing everything again](developers/indexing.md#7-changing-the-embedding-model).

**Providers retire models**, often within one or two years, and the service stops answering when
that happens. Watch their announcements, such as [OpenAI's
list](https://developers.openai.com/api/docs/deprecations). Changing a chat model is one line in
`.env`.

`.env.example` uses OpenAI's `gpt-6-luna` and `text-embedding-3-small`. We have not measured
`gpt-6-luna`: the results in this documentation were obtained with GPT-5 mini and GPT-5 nano,
which OpenAI retired in December 2026 and which it recommends replacing with newer models such
as this one.

## How far each is tested

Unit tests check that every provider builds its clients with the right settings. OpenAI and
Ollama have also been run for real. If you use another one, please report how it goes.

The model has to support structured output, because the router depends on it. Small local
models vary a lot here; try yours with `make run-eval-adversarial`.

## Local models with Ollama

Nothing leaves your server and there is no bill per question. In exchange, answers are
weaker, and slow without a GPU. Ollama and the two models below take about 11 GB of disk, besides
what Ragling needs.

```bash
EXTRAS=ollama
COMPOSE_PROFILES=ollama                       # starts and stops Ollama with the rest
AI_SERVICE_CHAT_MODEL_PROVIDER=ollama
AI_SERVICE_ENDPOINT=http://ollama:11434        # http://localhost:11434 without Docker
AI_SERVICE_API_KEY=none                        # not used, but the evaluation scripts expect a value
AI_SERVICE_CHAT_DEPLOYMENT_NAME=qwen2.5:3b-instruct
AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME=embeddinggemma
AI_SERVICE_EMBEDDING_DIMENSIONS=768
RAG_FINAL_K=8                                  # fewer chunks, faster without a GPU
```

```bash
docker compose up -d --wait ollama
docker compose exec ollama ollama pull qwen2.5:3b-instruct
docker compose exec ollama ollama pull embeddinggemma
docker compose up --build -d
```

**Tested** in December 2026 on the nine sample documents, from indexing to answers, in English
and Spanish. Local embeddings searched almost as well as OpenAI's, so they are a good choice
even with a paid chat model:

| Embeddings | Right document found (of 90) | Evidence found (of 86) |
|---|---|---|
| OpenAI `text-embedding-3-small` | 90 | 81 |
| `embeddinggemma` | 90 | 80 |
| `nomic-embed-text` | 90 | 77 |

For chat we tried `qwen2.5:3b-instruct` and `qwen3:1.7b`. Things to know:

- **Small models follow the rules less well.** Both answered a general knowledge question from
  memory, although no document covered it, and `qwen2.5:3b-instruct` let through some requests
  it should have refused. Use the largest model your hardware runs comfortably.
- **Citations can be missing.** `qwen2.5:3b-instruct` answered correctly from the documents and often
  did not cite them, so `sources` was empty.
- **Say the language of each document** when you add it, with `-F language=en`. The same model took
  documents in English for Spanish, which makes the search by words worse.
- **Turn reasoning off** with `{"reasoning": false}` in `AI_SERVICE_CHAT_OPTIONS` and
  `AI_SERVICE_CHAT_NANO_OPTIONS`. Some models, such as `qwen3:4b`, ignore it: avoid them.
- **Context window.** Ollama's default without a GPU is 4,096 tokens, and it cuts longer prompts
  without an error. Ragling asks for 16,384. To change it: `AI_SERVICE_CHAT_OPTIONS={"num_ctx":
  8192}`, and the same in `AI_SERVICE_CHAT_NANO_OPTIONS`.

## Models that reason first

Some models think before answering, and that hidden text is billed as output. The router
needs only a little of it. `AI_SERVICE_CHAT_OPTIONS` and `AI_SERVICE_CHAT_NANO_OPTIONS` pass JSON
to the provider's client, for example `{"reasoning_effort": "low"}` with OpenAI. The
names and values depend on the provider and the model.

In our tests `low` cut cost by about a third and response time almost by half. `minimal`
made the router unreliable: it sent some requests down the wrong path. Run
`make run-eval-adversarial` after changing this.

## Mixing providers

Embeddings can come from a different provider than chat. Anthropic for chat with local
embeddings:

```bash
EXTRAS="anthropic ollama"
COMPOSE_PROFILES=ollama
AI_SERVICE_CHAT_MODEL_PROVIDER=anthropic
AI_SERVICE_API_KEY=...
AI_SERVICE_CHAT_DEPLOYMENT_NAME=...
AI_SERVICE_EMBEDDING_PROVIDER=ollama
AI_SERVICE_EMBEDDING_ENDPOINT=http://ollama:11434   # http://localhost:11434 without Docker
AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME=nomic-embed-text
AI_SERVICE_EMBEDDING_DIMENSIONS=768
```

Credentials are shared only when both use the same provider. `AI_SERVICE_EMBEDDING_DIMENSIONS`
must match what the model returns. See [changing the embedding
model](developers/indexing.md#7-changing-the-embedding-model) before switching on a database
that already has documents.

To use a provider that is not in the list, see [extending](developers/extending.md#an-ai-provider).
