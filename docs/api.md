# API

Every endpoint and field. To learn how to use them, start with [managing documents](documents.md)
and [asking questions](asking.md). A running service with `ENV=development` also lets you try them
at `/docs`, and describes them for tools at `/openapi.json`.

Addresses are written as they have to be called: some end in `/`. Requests and answers are JSON,
except when adding a document. Fields in **bold** are required.

This page is generated from the code by `scripts/generate_api_docs.py`.

## Documents

Needs an [API key, or a token with permission](authentication.md#managing-content). Guide: [Managing documents](documents.md).

### `POST /api/v1/documents`

Submit content for indexing: files, URLs and text, in any combination. Everything else is optional. Submitting an `external_id` again replaces that document, metadata included. Indexing runs in the background.

Send a form (`multipart/form-data`):

| Field | Type | Notes |
|---|---|---|
| `files` | list of file | Up to 20 |
| `urls` | list of text | Up to 20 |
| `text` | text or null | Plain text or Markdown |
| `external_id` | text or null | Your own id for the document. Up to 255 characters |
| `title` | text or null |  |
| `description` | text or null |  |
| `authors` | list of text |  |
| `tags` | list of text |  |
| `published_at` | date or null | As YYYY-MM-DD |
| `language` | text or null | ISO 639-1 code. Detected when omitted |
| `public_url` | text or null | Where readers can open it. Answers link to it |
| `available` | true/false | False indexes it but keeps it out of answers. `true` by default |

Answers `202` with: [DocumentAccepted](#documentaccepted)

### `GET /api/v1/documents`

All documents, latest first, hidden ones included.

| Parameter | Type | Notes |
|---|---|---|
| `external_id` | text or null |  |
| `status` | `pending` or `indexed` or `stale` or `archived` or `error` or null |  |
| `limit` | integer | Up to 200; `50` by default |
| `offset` | integer | `0` by default |

Answers `200` with: list of [DocumentOut](#documentout)

### `GET /api/v1/documents/{document_id}`

The state, details and summary of a document.

| Parameter | Type | Notes |
|---|---|---|
| **`document_id`** | UUID |  |

Answers `200` with: [DocumentOut](#documentout)

### `PATCH /api/v1/documents/{document_id}`

Change metadata or availability. Hiding and showing are free and immediate.

| Parameter | Type | Notes |
|---|---|---|
| **`document_id`** | UUID |  |

Send: [DocumentPatch](#documentpatch)

Answers `200` with: [DocumentAccepted](#documentaccepted)

### `DELETE /api/v1/documents/{document_id}`

Remove a document. It leaves the answers now and storage shortly after.

| Parameter | Type | Notes |
|---|---|---|
| **`document_id`** | UUID |  |

Answers `202`.

### `GET /api/v1/documents/{document_id}/chunks`

Inspect exactly what was embedded for a document, in reading order.

| Parameter | Type | Notes |
|---|---|---|
| **`document_id`** | UUID |  |
| `limit` | integer | Up to 200; `50` by default |
| `offset` | integer | `0` by default |

Answers `200` with: list of [ChunkOut](#chunkout)

## Indexing queue

Needs an [API key, or a token with permission](authentication.md#managing-content). Guide: [Managing documents](documents.md).

### `GET /api/v1/indexing/queue`

The indexing jobs, latest first. `status_filter` can be `pending`, `processing`, `completed`, `failed` or `cancelled`.

| Parameter | Type | Notes |
|---|---|---|
| `status_filter` | text or null |  |
| `limit` | integer | `50` by default |
| `offset` | integer | `0` by default |

Answers `200` with: list of [IndexingQueueItem](#indexingqueueitem)

### `POST /api/v1/indexing/queue/{job_id}/retry`

Reset a failed or cancelled job so it will be picked up by the worker.

| Parameter | Type | Notes |
|---|---|---|
| **`job_id`** | UUID |  |

Answers `200` with: [IndexingQueueItem](#indexingqueueitem)

## Answers

Needs a [user's token, or the service key](authentication.md). Guide: [Asking questions](asking.md).

### `POST /api/v1/chat/responses/`

Ask something and get the whole answer at once.

Send: [CreateResponseRequest](#createresponserequest)

Answers `200` with: [ResponseObject](#responseobject)

### `POST /api/v1/chat/responses/stream`

Ask something and get the answer while it is being written.

Send: [CreateResponseRequest](#createresponserequest)

Answers `200` with [events](asking.md#stream-the-answer).

### `GET /api/v1/chat/responses/{response_id}`

Read again an answer already given. `response_id` is the id of the conversation. The latest answer is returned unless `message_id` says which one.

| Parameter | Type | Notes |
|---|---|---|
| **`response_id`** | text |  |
| `message_id` | text or null |  |

Answers `200` with: [ResponseObject](#responseobject)

## Conversations

Needs a [user's token, or the service key](authentication.md). Guide: [Asking questions](asking.md).

### `GET /api/v1/chat/conversations/`

The caller's conversations, latest first. Archived ones are left out.

Answers `200` with: [ListResponse-ConversationObject](#listresponse-conversationobject)

### `GET /api/v1/chat/conversations/{conversation_id}`

One conversation, without its messages.

| Parameter | Type | Notes |
|---|---|---|
| **`conversation_id`** | text |  |

Answers `200` with: [ConversationObject](#conversationobject)

### `PATCH /api/v1/chat/conversations/{conversation_id}`

Rename or archive a conversation. Only the fields sent change.

| Parameter | Type | Notes |
|---|---|---|
| **`conversation_id`** | text |  |

Send: [ConversationUpdateRequest](#conversationupdaterequest)

Answers `200` with: [ConversationUpdateResponse](#conversationupdateresponse)

### `GET /api/v1/chat/conversations/{conversation_id}/items`

The messages of a conversation, oldest first, with the sources of each answer.

| Parameter | Type | Notes |
|---|---|---|
| **`conversation_id`** | text |  |

Answers `200` with: [ListResponse-ConversationItem](#listresponse-conversationitem)

## Memories

Needs a [user's token, or the service key](authentication.md). Guide: [Asking questions](asking.md).

### `GET /api/v1/chat/memory/`

List all memories for the current user.

Answers `200` with: [MemoryListResponse](#memorylistresponse)

### `PUT /api/v1/chat/memory/{key}`

Create or update a memory for the current user.

| Parameter | Type | Notes |
|---|---|---|
| **`key`** | text |  |

Send: [MemoryItem](#memoryitem)

Answers `200` with: [MemoryItemResponse](#memoryitemresponse)

### `DELETE /api/v1/chat/memory/{key}`

Delete a specific memory for the current user.

| Parameter | Type | Notes |
|---|---|---|
| **`key`** | text |  |

Answers `204`.

## Ratings

Needs a [user's token, or the service key](authentication.md). Guide: [Asking questions](asking.md).

### `POST /api/v1/feedback/`

Rate an answer: 1 for good, 0 for bad. Rating it again replaces the rating. With a `trace_id`, the rating is also sent to Langfuse.

Send: [FeedbackInput](#feedbackinput)

Answers `201` with: [FeedbackResponse](#feedbackresponse)

### `GET /api/v1/feedback/{message_id}`

The rating of an answer in one of the caller's conversations.

| Parameter | Type | Notes |
|---|---|---|
| **`message_id`** | text |  |

Answers `200` with: [FeedbackResponse](#feedbackresponse)

## Assistant

Needs no credentials.

### `GET /api/v1/config/`

The assistant's name, for your interface.

Answers `200` with: [ConfigResponse](#configresponse)

## Data types

### AssistantConversationItem

| Field | Type | Notes |
|---|---|---|
| `object` | `conversation.item` |  |
| **`id`** | text |  |
| `type` | `message` |  |
| `role` | `assistant` |  |
| `status` | `completed` |  |
| **`content`** | list of [OutputItemText](#outputitemtext) |  |
| `sources` | list of [Source](#source) |  |

### AssistantOutputItem

| Field | Type | Notes |
|---|---|---|
| `object` | `response.output_item` |  |
| **`id`** | text |  |
| `type` | `message` |  |
| `role` | `assistant` |  |
| `status` | `completed` |  |
| **`content`** | list of [OutputItemText](#outputitemtext) |  |

### ChunkOut

| Field | Type | Notes |
|---|---|---|
| **`id`** | text |  |
| **`content`** | text |  |
| **`metadata`** | object |  |

### ConfigResponse

| Field | Type | Notes |
|---|---|---|
| **`assistant_name`** | text |  |

### ConversationObject

| Field | Type | Notes |
|---|---|---|
| `object` | `conversation` |  |
| **`id`** | text |  |
| **`created_at`** | integer | Unix time |
| `title` | text or null |  |
| `status` | `active` or `archived` | `active` by default |
| `is_archived` | true/false | `false` by default |
| `metadata` | object or null |  |

### ConversationUpdateRequest

| Field | Type | Notes |
|---|---|---|
| `title` | text or null | Up to 200 characters |
| `is_archived` | true/false or null |  |
| `metadata` | object or null |  |

### ConversationUpdateResponse

| Field | Type | Notes |
|---|---|---|
| `object` | `conversation` |  |
| **`id`** | text |  |
| `title` | text or null |  |
| **`is_archived`** | true/false |  |
| `metadata` | object or null |  |

### CreateResponseRequest

| Field | Type | Notes |
|---|---|---|
| **`input`** | text or list of [TextInputItem](#textinputitem) | The message, up to 8,000 characters. Of a list, only the last item is used |
| `conversation_id` | text or null | Continues that conversation. Without it, a new one starts. Up to 64 characters |
| `previous_response_id` | text or null | Has no effect, and is refused without `conversation_id`. Up to 64 characters |
| `store` | true/false | Accepted for compatibility and ignored. `true` by default |
| `instructions` | text or null | Accepted for compatibility and ignored. Up to 4,000 characters |

### DocumentAccepted

| Field | Type | Notes |
|---|---|---|
| **`document`** | [DocumentOut](#documentout) |  |
| `job_id` | UUID or null | Indexing job to follow. Null when nothing has to be indexed |

### DocumentInput

| Field | Type | Notes |
|---|---|---|
| **`kind`** | text | `file`, `url` or `text` |
| `name` | text or null |  |
| `url` | text or null |  |
| `size` | integer or null |  |

### DocumentOut

| Field | Type | Notes |
|---|---|---|
| **`id`** | UUID |  |
| **`external_id`** | text |  |
| **`status`** | text | `pending`, `indexed` or `error` |
| **`available`** | true/false | False: hidden from answers |
| **`title`** | text or null |  |
| `description` | text or null |  |
| `authors` | list of text |  |
| `tags` | list of text |  |
| `published_at` | date or null |  |
| `language` | text or null | Declared, or detected |
| `public_url` | text or null |  |
| `summary` | text or null |  |
| `inputs` | list of [DocumentInput](#documentinput) |  |
| `failed_inputs` | list of text | Inputs that could not be read in the last indexing run |
| **`chunk_count`** | integer or null |  |
| **`last_indexed_at`** | date and time or null |  |
| **`created_at`** | date and time |  |
| **`updated_at`** | date and time |  |

### DocumentPatch

Only the fields present in the request change.

| Field | Type | Notes |
|---|---|---|
| `title` | text or null | Up to 500 characters |
| `description` | text or null | Up to 5,000 characters |
| `authors` | list of text or null | Up to 50 |
| `tags` | list of text or null | Up to 50 |
| `published_at` | date or null |  |
| `language` | text or null | ISO 639-1 code. Detected from the content when omitted |
| `public_url` | text or null | Where readers can find it. Cited as the source in answers. Up to 2,048 characters |
| `available` | true/false or null | False hides the document from answers without deleting it |

### FeedbackInput

| Field | Type | Notes |
|---|---|---|
| **`message_id`** | text | The `id` of the answer. Up to 255 characters |
| **`thread_id`** | text | The `conversation_id`. Up to 255 characters |
| `trace_id` | text or null | Up to 255 characters |
| **`score`** | integer | 1 for good, 0 for bad |
| `comment` | text or null | Up to 2,000 characters |
| `feedback_scope` | `message` or `conversation` | `message` by default |

### FeedbackResponse

| Field | Type | Notes |
|---|---|---|
| **`id`** | UUID |  |
| **`message_id`** | text |  |
| **`thread_id`** | text |  |
| **`score`** | integer |  |
| **`comment`** | text or null |  |
| **`feedback_scope`** | text |  |
| **`created_at`** | date and time |  |

### IndexingQueueItem

| Field | Type | Notes |
|---|---|---|
| **`id`** | UUID |  |
| **`document_source_id`** | UUID or null |  |
| **`source_type`** | text |  |
| **`source_id`** | text |  |
| **`operation`** | text |  |
| **`status`** | text |  |
| **`attempts`** | integer |  |
| **`max_attempts`** | integer |  |
| **`error_message`** | text or null |  |
| **`scheduled_at`** | date and time |  |
| **`started_at`** | date and time or null |  |
| **`completed_at`** | date and time or null |  |
| **`created_at`** | date and time |  |

### ListResponse-ConversationItem

| Field | Type | Notes |
|---|---|---|
| `object` | `list` |  |
| **`data`** | list of [UserConversationItem](#userconversationitem) or [AssistantConversationItem](#assistantconversationitem) |  |
| `first_id` | text or null |  |
| `last_id` | text or null |  |
| `has_more` | true/false | Always false: lists are not split in pages. `false` by default |

### ListResponse-ConversationObject

| Field | Type | Notes |
|---|---|---|
| `object` | `list` |  |
| **`data`** | list of [ConversationObject](#conversationobject) |  |
| `first_id` | text or null |  |
| `last_id` | text or null |  |
| `has_more` | true/false | Always false: lists are not split in pages. `false` by default |

### MemoryItem

A single user-level memory entry.

| Field | Type | Notes |
|---|---|---|
| **`key`** | text | Unique key for this memory (e.g. 'name', 'location'). Up to 100 characters |
| **`content`** | text | The memory content in natural language. Up to 4,000 characters |
| `category` | `identity` or `preference` or `fact` | Memory category. `fact` by default |

### MemoryItemResponse

Memory item as returned by the API.

| Field | Type | Notes |
|---|---|---|
| **`key`** | text |  |
| **`content`** | text |  |
| `category` | text or null |  |
| `created_at` | text or null |  |
| `updated_at` | text or null |  |

### MemoryListResponse

Response for listing all user memories.

| Field | Type | Notes |
|---|---|---|
| **`items`** | list of [MemoryItemResponse](#memoryitemresponse) |  |

### OutputItemText

| Field | Type | Notes |
|---|---|---|
| `type` | `output_text` |  |
| **`text`** | text |  |

### ResponseObject

| Field | Type | Notes |
|---|---|---|
| `object` | `response` |  |
| **`id`** | text | Id of the message. Use it to rate the answer |
| **`created_at`** | integer | Unix time |
| `status` | `completed` or `in_progress` or `failed` | `completed` by default |
| **`output`** | list of [AssistantOutputItem](#assistantoutputitem) |  |
| **`output_text`** | text | The answer, as Markdown |
| **`conversation_id`** | text | Send it back to continue |
| `title` | text or null | Title of the conversation |
| **`sources`** | list of [Source](#source) | The ones cited in the text, and no others |
| `trace_id` | text or null | Id of the trace in Langfuse, if it is set up |

### Source

| Field | Type | Notes |
|---|---|---|
| **`number`** | integer | The text cites this source as [number] |
| `title` | text or null |  |
| `url` | text or null | Null when the document has no public address |
| `document_id` | text or null | The external_id it was submitted with |

### TextInputItem

| Field | Type | Notes |
|---|---|---|
| `role` | `user` |  |
| **`content`** | text | Up to 8,000 characters |

### UserConversationItem

| Field | Type | Notes |
|---|---|---|
| `object` | `conversation.item` |  |
| **`id`** | text |  |
| `type` | `message` |  |
| `role` | `user` |  |
| `status` | `completed` |  |
| **`content`** | list of [OutputItemText](#outputitemtext) |  |
