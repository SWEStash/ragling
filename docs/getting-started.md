# Getting started

This tutorial installs Ragling on your computer, gives it a short document and asks about it. You
need no experience with AI. Allow about 15 minutes, mostly waiting for the first build.

## What you need

- **Docker**, with Compose. [Docker Desktop](https://docs.docker.com/get-started/get-docker/)
  includes both on Windows and Mac. On Windows, type the commands in a
  [WSL](https://learn.microsoft.com/en-us/windows/wsl/install) terminal.
- **Git**, and about 10 GB of free disk. Ragling and its database take about 5 GB, mostly the
  programs and models that read PDFs and scans, whichever AI provider you use. The rest is used
  while building.
- **An API key from an AI provider.** The file you will edit comes ready for OpenAI, whose keys are
  created at [platform.openai.com](https://platform.openai.com/api-keys) in an account with credit.
  A ChatGPT subscription does not include it. With OpenAI this tutorial costs less than five cents.
  [Other providers](providers.md#settings-for-each-provider) work the same way, changing a few more
  lines in step 2. [Local models](providers.md#local-models-with-ollama) need no key, but about 11 GB more
  of disk.

## 1. Download it

```bash
git clone https://github.com/SWEStash/ragling.git
cd ragling
cp .env.example .env
```

## 2. Set three values

Open the file `.env` in a text editor, find these lines and leave them like this, with your own
key in the first one. Remove the `#` at the start of the third:

```bash
AI_SERVICE_API_KEY=your-key
M2M_API_KEYS=a-long-random-string
OVERRIDE_AUTH_DISABLED=true
```

The first pays for the models. The second is a password of your choice for managing documents.
The third turns off logins, so that you can try it right away. It is only for trials: the
service ignores it in production.

If your key is not from OpenAI, change also [the lines of your
provider](providers.md#settings-for-each-provider).

## 3. Start it

```bash
docker compose up --build -d
```

The first time, this takes about 5 to 10 minutes, because it downloads the models that read PDFs and
scans. Later starts take seconds. Then check that it answers:

```bash
curl http://localhost:8000/
```

```json
{"service":"OK","time":1798406747.29}
```

If it does not answer yet, wait half a minute. If it still does not, `docker compose logs api`
says why.

## 4. Add a document

The repository includes the handbook of a made-up library:

```bash
curl -H "X-API-Key: a-long-random-string" http://localhost:8000/api/v1/documents \
  -F files=@examples/volunteer-handbook.md \
  -F external_id=handbook \
  -F title="Volunteer handbook"
```

The answer says `"status": "pending"`. The service is now reading the document, which takes
about 15 seconds. Look at it again until it says `"indexed"`:

```bash
curl -H "X-API-Key: a-long-random-string" http://localhost:8000/api/v1/documents
```

## 5. Ask

```bash
curl http://localhost:8000/api/v1/chat/responses/ \
  -H "Content-Type: application/json" \
  -d '{"input": "How do I request a day off?"}'
```

The answer has more fields. These are the ones that matter now, and the words will vary:

```json
{
  "output_text": "Ask the shift coordinator at least two weeks ahead to request a day off. [1] Requests for December must arrive before 15 November, and the coordinator will answer within five days. [1]",
  "conversation_id": "492e0e67-35ce-4432-a56c-c6ca9f2a6e60",
  "sources": [
    {"number": 1, "title": "Volunteer handbook", "url": null, "document_id": "handbook"}
  ]
}
```

If you get `Internal Server Error` instead, the provider usually refused the key or does not have the
model. `docker compose logs api | grep "Error code"` says which.

The `[1]` in the text is the first of the `sources`.

Now ask something the handbook does not say:

```bash
curl http://localhost:8000/api/v1/chat/responses/ \
  -H "Content-Type: application/json" \
  -d '{"input": "How much does it cost to rent the meeting room?"}'
```

> The provided documents do not state the cost to rent the meeting room.

It has no sources, because there is nothing to cite. Saying "I do not know" is as important as
answering well.

## 6. Try your own

Add one of your own documents, changing the file, the `external_id` and the title. A PDF or Word
file works the same way. If you prefer to click, every request can also be made from a web page at
<http://localhost:8000/docs>.

## Stop it

```bash
docker compose down      # stops it and keeps the documents
docker compose down -v   # also deletes the documents and conversations
```

## Next

- [How it works](how-it-works.md) explains what just happened, and what to expect from it.
- [Asking questions](asking.md) connects it to a website or app.
- [Installing and running](operations.md) takes it to real users.
