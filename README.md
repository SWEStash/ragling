<div align="center">
  <img src="docs/assets/ragling.svg" alt="" width="200">
  <h1>Ragling</h1>
  <p><strong>Ask questions to your own documents, on a small budget.</strong></p>

[![CI](https://github.com/SWEStash/ragling/actions/workflows/ci.yml/badge.svg)](https://github.com/SWEStash/ragling/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

Ragling is a service you host yourself. You give it files, web pages or text, and it answers
questions about them in natural language, citing its sources. This technique is called RAG
(retrieval-augmented generation). It is meant for non-profits, schools, public offices and
small teams that cannot pay for a managed platform.

It has no user interface: it is an API for your website, app or chat bot. It runs as one process
and one PostgreSQL database.

**[See it answer](https://swestash.github.io/ragling/)**, or [read the
documentation](https://swestash.github.io/ragling/docs/), also [here on GitHub](docs/README.md).

## Quick start

You need [Docker](https://docs.docker.com/get-started/get-docker/), about 10 GB of free disk to
build the image, and an API key from an AI provider: OpenAI, Anthropic, Google, Amazon Bedrock,
Mistral or any service with OpenAI's API. [Local models](docs/providers.md#local-models-with-ollama)
need no key.

```bash
git clone https://github.com/SWEStash/ragling.git && cd ragling
cp .env.example .env
```

In `.env`, find these three lines and leave them like this, with your key. The file comes ready for
OpenAI. For another provider, [change a few more lines](docs/providers.md#settings-for-each-provider):

```bash
AI_SERVICE_API_KEY=your-key
M2M_API_KEYS=a-long-random-string
OVERRIDE_AUTH_DISABLED=true            # no logins, for trials only
```

Start it. The first build takes 5 to 10 minutes:

```bash
docker compose up --build -d
```

Add the example document, a handbook of a made-up library:

```bash
curl -H "X-API-Key: a-long-random-string" http://localhost:8000/api/v1/documents \
  -F files=@examples/volunteer-handbook.md -F title="Volunteer handbook"
```

Wait about 15 seconds while it is read, and ask:

```bash
curl http://localhost:8000/api/v1/chat/responses/ \
  -H "Content-Type: application/json" -d '{"input": "How do I request a day off?"}'
```

The answer is in `output_text`, and what it cites in `sources`. You can try every endpoint at
<http://localhost:8000/docs>.

If something fails, the [tutorial](docs/getting-started.md) goes step by step. When you are
ready for real users, see [installing and running it](docs/operations.md).

## What it does

- **Reads** PDF, Word, PowerPoint, Excel, HTML, Markdown, text, scans, ZIP and RAR files, web
  pages and YouTube transcripts. See [what it can read](docs/documents.md#what-it-can-read).
- **Cites** the exact documents each statement comes from, and says so when they do not have the
  answer.
- **Keeps** conversations, remembers facts about each user, and streams its answers.
- **Answers in the user's language**, whichever language the documents are in.
- **Accepts your logins**, from any OpenID Connect provider such as Keycloak, Auth0 or Google,
  or from [your own backend](docs/authentication.md).
- **Lets you check it**, with an evaluation you can [run on your own
  documents](docs/developers/evaluation.md#evaluating-on-your-own-documents) and optional traces
  in Langfuse.

## How it keeps costs down

- **It only searches when it needs to.** A small model reads each message first. Greetings
  never reach the main model, and rewording an answer does not search again.
- **Small jobs can use a cheaper model** than the answers: routing, titles and summaries.
- **No paid reranker.** Searches by meaning and by words are combined inside PostgreSQL.
- **Nothing is indexed twice.** Unchanged documents are skipped, and hiding or showing one is free.
- **Writing requests unrelated to the documents are refused** without calling the main model, and
  each user has a limit.

| | Cost per 1,000 | Median time |
|---|---|---|
| New questions | $1.93 | 7 s |
| Follow-up questions | $2.24 | 7 s |
| Greetings | $0.12 | 3 s |
| Documents indexed (about 2,000 tokens each) | $0.57 | |

Measured in December 2026 on nine sample documents, with GPT-5 mini for answers, GPT-5 nano for
the small jobs and `text-embedding-3-small`. OpenAI has retired both chat models since, so
expect other figures with the current ones. They come from the tokens used and list prices,
without hosting. [Measure your own](docs/developers/evaluation.md#measuring-cost), and see [how
good the answers were](docs/developers/decisions.md#results-on-the-samples).

## Before using it with real people

- Follow the [production steps](docs/operations.md#go-to-production).
- Your documents and questions are sent to your AI provider, unless you run local models. See
  [data and privacy](docs/privacy.md).
- Answers can be wrong. Show the cited sources next to them.

## Contributing

Bug reports, and reports on how a provider or language works for you, are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) and the [developer guide](docs/developers/README.md). Report
security problems [in private](SECURITY.md). What changed in each version is in the
[changelog](CHANGELOG.md).

## License

[MIT](LICENSE), including the sample documents and evaluation questions, which were written
for this project. Dependencies keep their own licenses.
