# Changelog

What users of the API and people who run it will notice. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 1.0, a minor version can change
the API.

## [0.6.1](https://github.com/SWEStash/ragling/compare/v0.6.0...v0.6.1) (2026-12-30)


**To upgrade from 0.6.0:** if you indexed documents with `gpt-6-luna`, index them again once, with
`docker compose exec api python -m scripts.reindex_all` or `make reindex-all`. About one in ten was
taken for another language, which made it harder to find.

### Fixed

* **indexing:** keep summaries and keyword search in the document's own language ([f30a3a2](https://github.com/SWEStash/ragling/commit/f30a3a2b0012c1ca6ee80e0d1798dcf680bc9a74))

## [0.6.0] - 2026-12-29

**To upgrade from 0.5:** back up, compare your `.env` with [the
settings](docs/configuration.md), and run `make reindex-all` once. If your prompts are in
Langfuse, [they must ask for citations](docs/operations.md#edit-the-prompts-in-langfuse).

### Added

- Content API: submit files, addresses and text, and list, describe, hide or remove documents.
- Choice of AI provider: OpenAI, Anthropic, Google, Bedrock, Mistral and Ollama, and others as
  separate packages. Embeddings can use a different one.
- Login with any OpenID Connect provider, permission to manage documents through a scope, and
  login methods as separate packages.
- Citations: answers mark each statement with `[1]`, which points to its source.
- Any language for documents and questions. English is the default.
- A Docker image ready to download, for Intel, AMD and ARM, with every provider inside. Docker
  Compose adds the database and optional local models.
- Evaluation, benchmark and cost measurement, also on your own documents.
- User and developer guides, and a website with them and a recorded demo.

### Changed

- `sources` has only the documents cited in the answer. Each has `number`, `title`, `url` and
  `document_id`.
- Answers use less text for the same evidence: 20 chunks of 256 tokens.
- Vector search uses an HNSW index.
- `RAG_THRESHOLD_SCORE` is 0.1 by default. If your `.env` sets it, compare.
- An indexing job interrupted by a crash is taken up again.
- Web pages are requested as Ragling, and no longer as a browser.

### Fixed

- Pages and files at `https://` addresses are read again.
- `/openapi.json` shows the version of Ragling.
- An empty message gets a `422`, and a question is answered even if its title cannot be written.
- Scanned PDFs are read. Every PDF now needs Tesseract, which the Docker image includes.
- Questions in a language different from the documents' are answered much more often.
- Text replaced or removed from a document no longer stays in open conversations.
- Requests for tables, files and examples about the user's own work are no longer refused.
- When nothing is found, the assistant says so and does not answer from memory.
- Small collections no longer lose matches by keyword.

### Security

- Limits for archives and uploads, stricter checks of addresses, and errors that reveal less.
- The log no longer shows passages of the documents, in library warnings, or part of a secret,
  when the settings are not valid.

## [0.5.3] - 2026-10-07

### Changed

- The limits for downloads and archives are settings.

## [0.5.2] - 2026-09-28

### Fixed

- The service starts with an empty list of allowed websites (CORS).

## [0.5.1] - 2026-09-22

### Fixed

- Sources come in order of relevance.

## [0.5.0] - 2026-09-11

### Added

- Documents can be hidden and deleted.
- Attempts to override the instructions, and tasks unrelated to the documents, are refused.

## [0.4.9] - 2026-09-03

### Changed

- Works with version 4 of the Langfuse client.

## [0.4.0 to 0.4.8] - 2026-06-19 to 2026-08-28

### Added

- Search in titles, authors, tags and dates, and detection of the language of each document.

### Fixed

- Indexing copes with duplicated documents, documents without files or language, and sites that
  refuse downloads.

### Security

- Feedback can only be read by its owner. Stricter authentication, limits and loading of addresses.

## [0.3.0] - 2026-06-06

### Added

- Limits of requests per user and per key.

## [0.2.0] - 2026-06-02

### Added

- Answers link to the public address of their sources.

## [0.1.0] - 2026-05-24

First version: indexing, search by meaning and by words, and conversations.

[0.6.0]: https://github.com/SWEStash/ragling/compare/v0.5.3...v0.6.0
[0.5.3]: https://github.com/SWEStash/ragling/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/SWEStash/ragling/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/SWEStash/ragling/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/SWEStash/ragling/compare/v0.4.9...v0.5.0
[0.4.9]: https://github.com/SWEStash/ragling/compare/v0.4.8...v0.4.9
[0.4.0 to 0.4.8]: https://github.com/SWEStash/ragling/compare/v0.3.0...v0.4.8
[0.3.0]: https://github.com/SWEStash/ragling/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/SWEStash/ragling/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/SWEStash/ragling/tree/v0.1.0
