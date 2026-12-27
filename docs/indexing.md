# Indexing

How content gets from the API into search. For the query side see
[rag_architecture.md](rag_architecture.md).

## 1. Submitting content

`POST /api/v1/documents` (`multipart/form-data`, header `X-API-Key`) accepts files,
URLs and text in any combination, and answers `202` with the document and a job id.

```bash
curl -H "X-API-Key: $KEY" http://localhost:8000/api/v1/documents \
  -F files=@report.pdf -F urls=https://example.org/page \
  -F external_id=report-2024 -F title="Annual report" \
  -F authors="Ana Example" -F tags=finance -F tags=2024 -F published_at=2024-12-31
```

| Field | Notes |
|---|---|
| `files`, `urls` | Repeatable, up to 20 of each |
| `text` | Plain text or Markdown |
| `external_id` | Your id for the document. Submitting it again **replaces** the document, metadata included |
| `title`, `description`, `authors`, `tags`, `published_at`, `language`, `public_url` | All optional. `authors` and `tags` are repeatable |
| `available` | `false` stores and indexes the document but keeps it out of answers |

At least one file, URL or non-empty text is required.

| Request | Effect |
|---|---|
| `GET /documents?external_id=&status=` | List |
| `GET /documents/{id}` | State, detected language, summary, and any input that could not be read |
| `GET /documents/{id}/chunks` | Exactly what was embedded |
| `PATCH /documents/{id}` | Change metadata or `available`. Only the fields sent change |
| `DELETE /documents/{id}` | Out of answers immediately; content removed shortly after |
| `GET /indexing/queue`, `POST /indexing/queue/{job_id}/retry` | Follow and retry jobs |

Accepted files: PDF, DOCX, PPTX, XLSX, HTML, Markdown, plain text, images (OCR) and
ZIP or RAR archives of those. The exact list is `UPLOAD_EXTENSIONS` in
`rag_api/services/indexing.py`. YouTube URLs are indexed from their transcript,
in the language spoken in the video when it can be told.

## 2. Tables

| Table | Holds |
|---|---|
| `document_sources` | One row per document, unique on `(source_type, source_id)`. `source_id` is the external id. `inputs` records what to index, so a re-index never needs the client |
| `document_chunks` | One row per chunk with its keyword index (`content_tsv`). `id` equals the vector's `langchain_id` |
| `<VECTORSTORE_COLLECTION_NAME>` | Chunk text, metadata and embedding, managed by `langchain-postgres` |
| `indexing_queue` | Jobs: `pending → processing → completed` or `failed` |
| `embedding_models` | Which embedding model each document was indexed with |

Uploaded files live in `UPLOAD_DIR/<document id>/` under random names; the client's file
name is only stored as data. Back this folder up together with the database.

## 3. Queue

The worker is a background task of the API process.

- **The newest request wins.** A pending job is replaced by a newer request. If one is
  already running, the new one waits behind it.
- **One job per document at a time**, enforced by a partial unique index, so several API
  processes can share a database.
- **Crashes are recovered.** A job still `processing` after `INDEXING_JOB_LEASE_MINUTES`
  is picked up again. After three attempts it is marked `failed`, since the document
  itself may be what kills the worker.
- **Failures are retried** after 5 and 25 minutes. A document that was indexed before
  stays searchable in its previous version.

## 4. What a job does

1. **Load** all inputs in parallel. One that fails is recorded in `failed_inputs`; the job
   fails only if none can be read.
2. **Stop if nothing changed**: same content, metadata and embedding model.
3. **Summarize.** One call to the nano model for a document with a single input. With
   several, one per input plus one overall. The call also detects the language. A
   failure is not fatal, and `INDEXING_SUMMARIES_ENABLED=false` skips the step.
4. **Split** into chunks of `INDEXING_CHUNK_SIZE` tokens (256, with 30 of overlap;
   [why](decisions.md#2-twenty-chunks-of-256-tokens-with-one-line-per-source)).
5. **Embed** each chunk with its context in front:

   ```
   [Metadata: Title: … | Authors: … | Tags: … | Date: …]
   [Summary: …]

   <chunk text>
   ```

   A chunk taken out of its document often does not say what it is about. This header
   does, and it makes names, tags and dates searchable.
6. **Swap.** New vectors are written first. Then, in one transaction, the new chunk rows
   replace the old ones. Old vectors go last. A failure at any point leaves the previous
   version working.

If old vectors cannot be removed they are harmless to keyword search but still take
space: `scripts/cleanup_orphan_chunks.py` finds and removes them.

## 5. Keyword index

Each document is indexed in one language, chosen in this order: the `language` sent by the
client, the detected one, `DEFAULT_LANGUAGE` (English). PostgreSQL knows the word forms of
about 30 languages, so "running" finds "run", and the same in French or Russian. In other
languages keyword search matches whole words only. In languages written without spaces, such
as Chinese or Japanese, it finds little, and semantic search does the work. The table is in
`rag_api/services/languages.py`.

A question only matches keywords in its own language. Questions in one language about
documents in another rely on semantic search.

`document_sources.metadata_tsv` indexes title, authors, tags and date the same way. Both
sides go through `unaccent`, so `Garcia` finds `García`.

## 6. Loading URLs safely

URLs come from API clients and are fetched by the server, so:

- only `INDEXING_ALLOWED_URL_SCHEMES` are accepted, and private, loopback and link-local
  addresses are refused;
- the address that was checked is the one connected to, which prevents DNS rebinding;
- downloads, archive members and extracted size are capped
  (`INDEXING_MAX_DOWNLOAD_MB`, `INDEXING_MAX_ARCHIVE_MEMBERS`,
  `INDEXING_MAX_DECOMPRESSED_MB`, `INDEXING_MEMORY_LIMIT_MB`);
- archives with links, or with members that would be written outside the temporary folder,
  are rejected.

Pages that need JavaScript, or sit behind a bot challenge, cannot be read. Download them
and upload the file.

## 7. Changing the embedding model

Vectors from different models cannot be compared. After changing
`AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME`, the API logs a warning on start; run
`make reindex-all`.

A new `INDEXING_CHUNK_SIZE` also applies to existing documents only after
`make reindex-all`.

If the number of dimensions changes too, set a new `VECTORSTORE_COLLECTION_NAME` as well,
because a collection has a fixed size:

```bash
uv run python scripts/reindex_all.py --from-collection <old name>
```

pgvector cannot index vectors above 2,000 dimensions. Larger ones work, but every search
scans the whole collection.

## 8. Docling models

PDF and image parsing uses Docling's layout and table models. The Docker image downloads
them while building, so the running container needs no access to Hugging Face. Outside
Docker they are downloaded on first use. OCR uses Tesseract, which has to be installed
with the language packs you need. English is the default; for others set `OCR_LANGUAGES`, for
example `eng+fra`, and rebuild the image. RAR archives need
`bsdtar` (package `libarchive-tools`), also included.
