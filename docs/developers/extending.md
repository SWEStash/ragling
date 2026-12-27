# Extending

How to add what Ragling does not include. AI providers and login methods can be separate
packages, without changing Ragling. The rest are small changes to its code.

## An AI provider

First check that you need it: any server that speaks OpenAI's API works with the provider `openai`
and `AI_SERVICE_ENDPOINT`.

Otherwise, write a package that exposes a `ProviderSpec` under the entry point group
`ragling.providers`:

```toml
[project.entry-points."ragling.providers"]
acme = "ragling_acme:SPEC"
```

```python
from rag_api.providers.base import ChatOptions, ProviderConfig, ProviderSpec


def build_chat(model: str, config: ProviderConfig, options: ChatOptions):
    return ChatAcme(model=model, api_key=config.api_key, **options.extra)


def build_embeddings(model: str, config: ProviderConfig, dimensions: int):
    return AcmeEmbeddings(model=model, api_key=config.api_key)


SPEC = ProviderSpec(
    name="acme", build_chat=build_chat, build_embeddings=build_embeddings
)
```

Both functions return LangChain objects: a chat model that supports structured output, and
embeddings. Leave `build_embeddings` out if the provider has none. `requires` says which
connection settings are mandatory, by default the API key. `rag_api/providers/mistral.py` is a
short real example. A package cannot replace an included provider.

Install the package next to Ragling and choose it with `AI_SERVICE_CHAT_MODEL_PROVIDER=acme`. To
propose one for Ragling itself, add a module to `rag_api/providers/`, register it in its
`__init__.py` and add its package as an extra in `pyproject.toml`.

## A login method

For anything other than [the included ones](../authentication.md), such as opaque tokens or a
session service, write a package that exposes an `AuthSpec` under the entry point group
`ragling.auth`, and choose it by name in `AUTH_PROVIDER`:

```toml
[project.entry-points."ragling.auth"]
acme = "ragling_acme:SPEC"
```

```python
from rag_api.auth import AuthSpec, AuthUnavailable, Identity, InvalidToken


def build(settings):  # once, at startup
    async def authenticate(token: str) -> Identity:
        session = await look_up(token)  # raise AuthUnavailable if it cannot be checked
        if session is None:
            raise InvalidToken("unknown session")
        return Identity(user_id=session.user_id, name=session.name)

    return authenticate


SPEC = AuthSpec(name="acme", build=build)
```

It must be fast, or keep a cache: it runs on every request. `scopes` in `Identity` is what
`AUTH_CONTENT_SCOPE` is compared with.

## A language

The models handle languages by themselves, so most need nothing. Two things in
`rag_api/services/languages.py` depend on the language:

- `_SEARCH_CONFIGS` says which PostgreSQL dictionary keyword search uses. Other languages still
  work, but match whole words only.
- `FIXED_REPLIES` has the messages sent without calling a model, such as refusals. Languages that
  are missing get them in English. Translations are welcome.

## A file type

Files are read with [Docling](https://docling-project.github.io/docling/). If it supports the
type, add the extension to `_SUPPORTED_EXTENSIONS` in `rag_api/services/indexing.py`, with a sample
and a test. If not, add a function that returns its text as LangChain documents and call it from
`_load_local_file`.

## Somewhere else to send ratings

Ratings are always stored in the database, and also sent to Langfuse if it is set up. To send
them to another tool, in `rag_api/services/feedback.py`:

1. Write a class with the method of the `ObservabilityBackend` protocol. It returns the id of
   the rating in that tool, or `None`:

    ```python
    class AcmeBackend:
        def post_score(
            self, trace_id: str, score: int, comment: str | None, idempotency_key: str
        ) -> str | None: ...
    ```

2. Return it from `get_observability_backend` when its settings are present. Keep `NullBackend` as
    the last case.
3. Add the settings, all optional, as described in [common changes](README.md#common-changes).

It runs after the answer is sent, so a slow or broken tool does not affect the user.
