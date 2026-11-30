# AI providers

| Provider | `AI_SERVICE_CHAT_MODEL_PROVIDER` | Install | Embeddings |
|---|---|---|---|
| OpenAI, and any server with its API | `openai` | included | yes |
| Azure OpenAI | `openai` with the `/openai/v1/` endpoint, or `azure_openai` | included | yes |
| Anthropic | `anthropic` | `uv sync --extra anthropic` | no |
| Google Gemini | `google` | `uv sync --extra google` | yes |
| Amazon Bedrock | `bedrock` | `uv sync --extra bedrock` | yes |
| Mistral | `mistral` | `uv sync --extra mistral` | yes |
| Ollama (local) | `ollama` | `uv sync --extra ollama` | yes |

With Docker, set `EXTRAS="anthropic ollama"` before `docker compose build`.

**How far each is tested.** Unit tests check that every provider builds its clients with
the right settings. Only Azure OpenAI has been run against the live service. If you use
another one, please report how it goes.

The model has to support structured output, because the router depends on it. Small local
models vary a lot here; try yours with `make run-eval-adversarial`.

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
AI_SERVICE_CHAT_MODEL_PROVIDER=anthropic
AI_SERVICE_API_KEY=...
AI_SERVICE_CHAT_DEPLOYMENT_NAME=...
AI_SERVICE_EMBEDDING_PROVIDER=ollama
AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME=nomic-embed-text
AI_SERVICE_EMBEDDING_DIMENSIONS=768
```

Credentials are shared only when both use the same provider. `AI_SERVICE_EMBEDDING_DIMENSIONS`
must match what the model returns. See
[changing the embedding model](indexing.md#7-changing-the-embedding-model) before switching
on a database that already has documents.

## Adding a provider

Publish a package that exposes a `ProviderSpec` under the entry point group
`ragling.providers`. No change to Ragling is needed:

```toml
[project.entry-points."ragling.providers"]
acme = "ragling_acme:SPEC"
```

`rag_api/providers/mistral.py` is a short example to copy. A package cannot replace a
built-in provider.
