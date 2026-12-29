# Data and privacy

What Ragling stores, what leaves your server and how to delete it. This page describes the
software. Your obligations towards the people who use it, such as telling them and choosing how
long to keep their messages, are yours.

## What leaves your server

| Goes to | What | When |
|---|---|---|
| Your AI provider | The text of each document | When it is indexed |
| Your AI provider | The person's message, the recent conversation, their memories and the passages found | On every question |
| Langfuse, only if you set it up | Questions, answers, passages, the internal user id and ratings | On every question |
| The websites you add as documents | A page request that says it comes from Ragling, with the address of this project | When they are indexed |
| Your identity provider, if you use one | A request for its public keys | From time to time. Nothing about users |

Ragling itself sends no statistics or telemetry anywhere. The first time a container starts, it
downloads from OpenAI a public list used to count tokens, so it needs internet access at that
moment, whatever your provider. Read what your provider does with the text it receives, and
where. With [local models](providers.md#local-models-with-ollama) and without Langfuse, no
question or document leaves your server.

## What is stored

Everything is in your PostgreSQL database, except the uploaded files, which are in the uploads
folder.

| Data | Where |
|---|---|
| The id of each user, as your login sends it | `users` |
| Conversations and their titles | `conversations` |
| Messages, with the passages used to answer | `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` |
| Memories, including the name if the token has it | `store` |
| Ratings and comments | `feedback` |
| Documents | `document_sources`, `document_chunks`, `rag_documents`, `indexing_queue` and the uploads folder |

In normal operation, questions and answers are not written to the log. An error can include some
text. Nothing is encrypted by Ragling: use an encrypted disk if you need it, also for the
backups.

**Nothing is deleted by itself.** Conversations stay until you remove them, and archiving one only
hides it from the list.

## Delete a person's data

There is no endpoint for this yet. In the database, with the id your login sends in place of
`THE-USER-ID`:

```sql
BEGIN;
CREATE TEMP TABLE gone AS
  SELECT u.id::text AS person, c.id::text AS conversation
  FROM users u LEFT JOIN conversations c ON c.user_id = u.id
  WHERE u.external_id = 'THE-USER-ID';
DELETE FROM feedback WHERE thread_id IN (SELECT conversation FROM gone);
DELETE FROM checkpoint_writes WHERE thread_id IN (SELECT conversation FROM gone);
DELETE FROM checkpoint_blobs WHERE thread_id IN (SELECT conversation FROM gone);
DELETE FROM checkpoints WHERE thread_id IN (SELECT conversation FROM gone);
DELETE FROM store WHERE prefix IN (SELECT 'memory.' || person FROM gone);
DELETE FROM users WHERE external_id = 'THE-USER-ID';
COMMIT;
```

To open the database: `docker compose exec db psql -U postgres ragling`. Backups, Langfuse and
your AI provider keep their own copies.

## Delete a document

`DELETE /api/v1/documents/{id}` removes the text, the index and the uploaded files. A record
with its title, summary and details stays, so that old conversations can tell that it was
removed. What the assistant already quoted stays in those conversations.
