# Managing documents

Documents are added and changed through the API, usually by a script. These endpoints need an
API key, or a token with permission: see [authentication](authentication.md#managing-content).
In the examples, `$KEY` is one of the keys in `M2M_API_KEYS`.

## Add a document

```bash
curl -H "X-API-Key: $KEY" http://localhost:8000/api/v1/documents \
  -F files=@handbook.pdf \
  -F external_id=handbook \
  -F title="Volunteer handbook" \
  -F tags=volunteers -F tags=rules \
  -F public_url=https://example.org/handbook
```

A document can be made of files, web addresses (`urls`) and plain text or Markdown (`text`), in any
combination, up to 20 files and 20 addresses. The answer comes at once, with the document and a
`job_id`. Reading and indexing happen in the background.

Three fields are worth filling in:

- **`external_id`**, your own id for the document. Sending the same one again **replaces** the
  document. Without it, you would get a second copy.
- **`title`, `authors`, `tags` and `published_at`**. They are searched, and the model sees them.
- **`public_url`**, a page where your readers can open the document. Answers link to it.

All of them are in the [API reference](api.md#documents).

## What it can read

| Kind | Details |
|---|---|
| Documents | PDF, Word (`.docx`), PowerPoint (`.pptx`), Excel (`.xlsx`), HTML, Markdown and plain text |
| Scans and photos of text | PDF, JPG, PNG, TIFF, BMP, GIF and WebP. A scanned page takes several seconds to read. The languages they are written in must be in [`OCR_LANGUAGES`](configuration.md#indexing) |
| Archives | ZIP and RAR containing any of the above |
| Web pages | Public ones. Pages that need JavaScript or a login cannot be read, and some sites, such as Wikipedia, refuse programs. Save those from your browser and send the file |
| YouTube | The transcript of the video |

**Not supported:**

- The old Office formats (`.doc`, `.xls`, `.ppt`). Save them in the new ones first.

## Load a folder

```bash
for f in documents/*.pdf; do
  curl -sH "X-API-Key: $KEY" http://localhost:8000/api/v1/documents \
    -F files=@"$f" -F external_id="$(basename "$f")" > /dev/null
done
```

Each key can make 100 requests per minute (`RATE_LIMIT_M2M_PER_MINUTE`), so pause between files if
you have more. Running the loop again is safe: documents that did not change are not
indexed again.

## Follow the indexing

```bash
curl -H "X-API-Key: $KEY" http://localhost:8000/api/v1/documents
curl -H "X-API-Key: $KEY" "http://localhost:8000/api/v1/indexing/queue?status_filter=failed"
```

| `status` of a document | Meaning |
|---|---|
| `pending` | Waiting for its first indexing. Documents are read one at a time, usually in 10 to 30 seconds each |
| `indexed` | Searchable |
| `error` | It could not be indexed after three attempts. The reason is the `error_message` of its job in the queue |

If some of the files or pages of a document could not be read, they are listed in its
`failed_inputs`, and the rest is indexed. A document being replaced keeps answering with its
previous text until the new one is ready.

Failed jobs are retried after 5 and 25 minutes. To retry one yourself:

```bash
curl -X POST -H "X-API-Key: $KEY" http://localhost:8000/api/v1/indexing/queue/$JOB_ID/retry
```

## Check what was read

When an answer is wrong or something is not found, look at the text first:

```bash
curl -H "X-API-Key: $KEY" http://localhost:8000/api/v1/documents/$ID/chunks
```

`$ID` is the `id` of the document, not your `external_id`. To find it:
`GET /api/v1/documents?external_id=handbook`.

## Change, hide or remove

| To | Do | Notes |
|---|---|---|
| Replace the content | Send it again with the same `external_id` | Send all the details too, since they are replaced as well |
| Change the title, tags or other details | `PATCH /api/v1/documents/{id}` with only what changes | Indexes the document again, because these details are searched |
| Hide it from answers | `PATCH` with `{"available": false}` | Immediate and free, and so is showing it again |
| Remove it | `DELETE /api/v1/documents/{id}` | Leaves the answers at once. Its content is removed shortly after |

```bash
curl -X PATCH -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  http://localhost:8000/api/v1/documents/$ID -d '{"available": false}'
```

What the assistant already said in a conversation stays there, even if it came from a document
that is now hidden or removed.

## Tips for better answers

- **Several focused documents work better than one huge file**: citations are clearer, and each
  gets its own title and tags.
- **Remove what is out of date.** With two versions of a rule, the model may use the old one. Add
  `published_at` when you need to keep both.
- **Prefer the original to a scan.** Text recognition makes mistakes.
- **Only add content you trust.** The model reads it, and text inside a document can try to
  give it instructions.
