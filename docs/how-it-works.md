# How it works

A short explanation for people who have not used a service like this before.

## The idea

A language model such as GPT knows a lot, but not your documents, and it can make things up.
**Retrieval-augmented generation (RAG)** works around both: before answering, the service looks
for the passages of your documents that deal with the question and gives them to the model,
with the instruction to answer only from them and to say where each point comes from.

So there are two separate moments:

```mermaid
flowchart LR
  add[You add a file,<br>web page or text] --> read[Read<br>the text] --> split[Split it<br>into chunks] --> index[(Index)]
```

```mermaid
flowchart LR
  ask[Somebody<br>asks] --> need{Search<br>needed?}
  need -- yes --> find[Find the best<br>chunks in the index] --> write[Write the answer<br>with citations]
  need -- no --> write
```

## When you add a document

1. **Reading.** The text is taken out of the file or web page. Scanned pages and images go
   through text recognition (OCR).
2. **Splitting.** The text is cut into *chunks* of about 200 words, because a whole document
   would be too much, and too expensive, to send with each question.
3. **Describing.** A small model writes a summary of the document. The title, authors, tags, date
   and summary go with each chunk to help the search.
4. **Indexing.** Each chunk is stored in two ways: as an *embedding*, a list of numbers that
   represents its meaning, and as a list of its words.

This happens in the background and takes from seconds to minutes. You pay your AI provider for
it once per document, not per question.

## When somebody asks

1. **Deciding.** A small model, the *router*, looks at the message and decides whether it needs a
   search. A greeting or "say it shorter" does not. A request to write a poem, or to forget the
   rules, is refused with a fixed message.
2. **Searching.** Two searches run at once. One compares meaning, so "holidays" finds "days off".
   The other compares words, so it finds codes and names. Their results are combined.
3. **Answering.** The main model receives the 20 best chunks and the conversation, and writes the
   answer with its citations.

## Words used in this guide

| Word | Meaning |
|---|---|
| Document | What you add: one or more files, web pages or texts, with a title and other details |
| Source | A document cited in an answer |
| Chunk | A piece of a document. The search finds chunks, not whole documents |
| Indexing | Making a document searchable |
| Embedding | The numbers that represent the meaning of a chunk |
| Token | The unit providers charge by. In English, about three quarters of a word |
| Router | The small model that decides what to do with each message |
| Conversation | A series of messages. Follow-up questions make sense inside it |
| Memory | A fact about one user, kept between conversations |

## What to expect from it

- **It answers from your documents and nothing else.** If they do not cover the question, it
  says so.
- **It can be wrong.** It can miss a passage or misread it. Show the sources, so that people can
  check.
- **It finds passages; it does not read everything each time.** "How do I ask for a day off?" works
  well. "How many documents mention holidays?" does not, because only the best chunks reach the
  model.
- **It is as good as the text it gets.** A blurry photo gives bad answers. You can
  [see the text it read](documents.md#check-what-was-read).
- **Everyone sees the same documents.** There are no permissions per document. For groups that
  must not see each other's content, run one service for each.

How each step works in detail is in the [architecture](developers/architecture.md).
