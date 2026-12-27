# Asking questions

How to connect a website, app or chat bot. The person asking is identified with a token: see
[authentication](authentication.md).

## Ask

```bash
curl http://localhost:8000/api/v1/chat/responses/ \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"input": "How do I request a day off?"}'
```

The final `/` in the address is needed. The part of the answer you will use:

```json
{
  "id": "lc_run--01a2...",
  "output_text": "Ask the shift coordinator at least two weeks ahead. [1]",
  "conversation_id": "5b1c...",
  "title": "Requesting a day off",
  "sources": [
    {
      "number": 1,
      "title": "Volunteer handbook",
      "url": "https://example.org/handbook",
      "document_id": "handbook"
    }
  ],
  "trace_id": null
}
```

A message can have up to 8,000 characters. The text is Markdown. Answers are short, a few
sentences, unless the person asks for more detail.

## Show the sources

The text cites its sources as `[1]`, `[2]`, and `sources` says what each number is.

- Only cited sources are listed. An answer that cites nothing has none, for example a greeting,
  or when the documents do not cover the question.
- `url` is where readers can open the document: its `public_url` or, without one, the web page it
  was read from. For a file without `public_url` it is `null`: show the title then. With
  `PUBLIC_CONTENT_BASE_URL` set, documents without a `public_url` link to
  `<that address>/<external_id>`.
- Numbers start again at 1 in every answer.
- `document_id` is the `external_id` you sent, or the document's `id` without one.

The model chooses what to cite. A citation is a good guide to where a point comes from,
not a proof.

## Continue a conversation

Without `conversation_id`, each message starts a new conversation. Send it back to ask a
follow-up question:

```json
{"input": "And who approves it?", "conversation_id": "5b1c..."}
```

| Request | For |
|---|---|
| `GET /api/v1/chat/conversations/` | The person's conversations, latest first, without archived ones |
| `GET /api/v1/chat/conversations/{id}/items` | The messages of one, with their sources |
| `PATCH /api/v1/chat/conversations/{id}` | Change its title or archive it |

The model sees the last 20 messages (`CONVERSATION_MESSAGE_WINDOW`). All of them stay stored.

## Stream the answer

`POST /api/v1/chat/responses/stream` takes the same body and sends the answer while it is being
written, as [server-sent
events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events):

| Event | Contains |
|---|---|
| `response.created` | The conversation id and title. Nothing is written yet |
| `response.output_item.added` | The message starts |
| `response.text.delta` | The next piece of text, in `delta`. Repeated |
| `response.text.done` | The whole text, in `text` |
| `response.done` | The complete answer in `response`, as without streaming, with its sources |
| `response.error` | Something failed, and nothing else follows |

Browsers' `EventSource` cannot send a `POST`, so read the stream with `fetch`:

```js
const reply = await fetch("https://rag.example.org/api/v1/chat/responses/stream", {
  method: "POST",
  headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
  body: JSON.stringify({ input: question }),
});
if (!reply.ok) throw new Error(`Ragling answered ${reply.status}`);

let pending = "";
for await (const part of reply.body.pipeThrough(new TextDecoderStream())) {
  pending += part;
  const events = pending.split("\n\n");
  pending = events.pop(); // the last one may be incomplete
  for (const event of events) {
    const data = JSON.parse(event.split("\ndata: ")[1]);
    if (data.type === "response.text.delta") showText(data.delta);
    if (data.type === "response.done") showSources(data.response.sources);
    if (data.type === "response.error") showError(data.error);
  }
}
```

If a browser calls Ragling directly, add your website to `BACKEND_CORS_ORIGINS`. Without
streaming, in Python:

```python
import httpx

reply = httpx.post(
    "https://rag.example.org/api/v1/chat/responses/",
    headers={"Authorization": f"Bearer {token}"},
    json={"input": "How do I request a day off?"},
    timeout=60,
)
reply.raise_for_status()
answer = reply.json()
print(answer["output_text"])
for source in answer["sources"]:
    print(f"[{source['number']}] {source['title']} {source['url'] or ''}")
```

## Remember things about a person

Memories are short facts that the assistant takes into account in all of a person's
conversations. Your application writes them; the assistant does not create them on its own,
except for the name, if the token includes it.

```bash
curl -X PUT http://localhost:8000/api/v1/chat/memory/team \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"key": "team", "content": "Volunteers with the children'\''s group"}'
```

`GET /api/v1/chat/memory/` lists them and `DELETE /api/v1/chat/memory/{key}` removes one.

## Collect ratings

```bash
curl http://localhost:8000/api/v1/feedback/ \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"message_id": "<id of the answer>", "thread_id": "<conversation_id>", "score": 1}'
```

`score` is 1 for good and 0 for bad, and `comment` is optional. Rating an answer again replaces the
rating. With Langfuse, send the `trace_id` of the answer as well to see the rating next to it.

## Errors

| Code | Meaning |
|---|---|
| `401` | The token is missing, invalid or expired |
| `403` | The conversation belongs to somebody else |
| `404` | It does not exist |
| `422` | The request is not valid. The answer says which field |
| `429` | Too many messages. `Retry-After` says how many seconds to wait |
| `500` | Something failed inside, often at the AI provider. Try again |
| `503` | The identity provider cannot be reached |

By default, each person can send 5 messages per minute and 50 per day. You can
[change it](configuration.md#limits).

Messages refused by the assistant, or by your provider's safety filter, are not errors. They get
a normal answer that says so.
