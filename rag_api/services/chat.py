from typing import Annotated, Optional
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_core.tools import tool
from langchain_core.vectorstores import VectorStore
from langchain_openai.chat_models.base import BaseChatModel
from langfuse import Langfuse
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt.tool_node import ToolNode, tools_condition
from langgraph.store.base import BaseStore
from pydantic import AnyUrl
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

# ---------------------------------------------------------------------------
# Fallback system prompt for the generate node.
#
# Uses Langfuse {{variable}} syntax so the same template can be pasted into
# the Langfuse prompt editor without modification.  When langfuse_client is
# None (or the remote fetch fails) this constant is used as the prompt.
# ---------------------------------------------------------------------------

_GENERATE_SYSTEM_PROMPT = (
    "You are a helpful assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know and ask them  "
    "if they wish to rephrase the question or ask another one. "
    "If you need more context, ask for it."
    "\n\n{{context}}"
)


def _sanitize_messages(messages: list) -> list:
    """
    Remove AIMessages with tool_calls that lack corresponding ToolMessages.

    This prevents OpenAI API errors when a previous graph turn was interrupted
    after the LLM emitted a tool_call but before the tool response was stored.
    """
    result = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg.type == "ai" and getattr(msg, "tool_calls", None):
            tool_call_ids = {tc["id"] for tc in msg.tool_calls}
            # Collect immediately following tool messages
            j = i + 1
            found_ids: set[str] = set()
            while j < len(messages) and messages[j].type == "tool":
                found_ids.add(messages[j].tool_call_id)
                j += 1
            if tool_call_ids.issubset(found_ids):
                result.extend(messages[i:j])
                i = j
            else:
                # Skip the orphaned AI message and any partial tool responses
                i = j
        else:
            result.append(msg)
            i += 1
    return result


def _merge_context_dicts(
    existing: dict[str, list[Document]], new: dict[str, list[Document]]
) -> dict[str, list[Document]]:
    """Merge per-turn context dicts, preserving all message-keyed entries."""
    return {**existing, **new}


# ---------------------------------------------------------------------------
# RAG Assistant and ChatSession classes - LangGraph
# ---------------------------------------------------------------------------


class RAGAssistant:
    """
    A class to represent a RAG (Retrieval-Augmented Generation) Assistant.
    """

    class State(MessagesState):
        """
        A class to represent the state of the RAG Assistant.
        """

        # Maps each AI message ID to the documents retrieved for that turn.
        # The reducer merges entries across turns without losing history.
        context_index: Annotated[dict[str, list[Document]], _merge_context_dicts]

    def __init__(
        self,
        vector_store: VectorStore,
        chat_model: BaseChatModel,
        checkpointer: Optional[BaseCheckpointSaver] = None,
        store: Optional[BaseStore] = None,
        callback_handler=None,
        score_threshold: float = 0.5,
        assistant_name: str = "Asistente",
        db_session_factory: Optional[async_sessionmaker] = None,
        retrieval_k: int = 10,
        langfuse_client: Optional[Langfuse] = None,
        generate_prompt_name: str = "rag-generate",
    ):
        """
        Initialize the RAGAssistant.

        Args:
            vector_store (VectorStore): The vector store for document retrieval.
            chat_model (BaseChatModel): The chat model for generating responses.
            callback_handler (Optional[CallbackHandler], optional): The callback handler for tracing. Defaults to None.
            score_threshold (float, optional): The score threshold for document retrieval. Defaults to 0.5.
            assistant_name (str, optional): The assistant's name used in the system prompt. Defaults to "Asistente".
            db_session_factory (Optional[async_sessionmaker], optional): Async session factory for BM25 queries. When provided, hybrid search is enabled.
            retrieval_k (int, optional): Number of candidates to fetch from each retriever before fusion. Defaults to 10.
            langfuse_client (Optional[Langfuse], optional): Langfuse client for remote prompt management. When provided, the generate node fetches the prompt by name from Langfuse, enabling versioning and evaluation. Falls back to _GENERATE_SYSTEM_PROMPT on error or when None.
            generate_prompt_name (str, optional): Name of the Langfuse text prompt used by the generate node. Defaults to "rag-generate".
        """
        self.vector_store = vector_store
        self.chat_model = chat_model
        self.checkpointer = checkpointer if checkpointer is not None else MemorySaver()
        self.store = store
        self.callback_handler = callback_handler
        self.score_threshold = score_threshold
        self.assistant_name = assistant_name
        self.db_session_factory = db_session_factory
        self.retrieval_k = retrieval_k
        self.langfuse_client = langfuse_client
        self.generate_prompt_name = generate_prompt_name
        self.graph = self._create_assistant()

    def _create_assistant(self):
        """
        Create the assistant's state graph.

        Returns:
            CompiledStateGraph: The compiled state graph of the assistant.
        """

        @tool(response_format="content_and_artifact")
        async def retrieve(query: str):
            """
            Retrieve documents from the database based on the query.
            Uses hybrid BM25 + vector search with Reciprocal Rank Fusion when a
            db_session_factory is available, otherwise falls back to vector-only search.

            Args:
                query (str): The query string.

            Returns:
                tuple: Serialized documents and the list of retrieved documents.
            """
            vector_results = (
                await self.vector_store.asimilarity_search_with_relevance_scores(
                    query, k=self.retrieval_k, score_threshold=self.score_threshold
                )
            )

            if self.db_session_factory is not None:
                bm25_results = await self._bm25_search(query, k=self.retrieval_k)
                retrieved_docs = self._rrf_fusion(vector_results, bm25_results)
            else:
                retrieved_docs = [doc for doc, _ in vector_results]

            serialized = "\n\n".join(
                (f"Source: {doc.metadata}\nContent: {doc.page_content}")
                for doc in retrieved_docs
            )
            return serialized, retrieved_docs

        async def query_or_respond(state: RAGAssistant.State):
            """
            Generate tool call for retrieval or respond if there is enough context.

            Args:
                state (RAGAssistant.State): The current state of the assistant.

            Returns:
                dict: The response messages.
            """
            llm_with_tools = self.chat_model.bind_tools([retrieve])
            response = await llm_with_tools.ainvoke(
                [
                    SystemMessage(
                        f"Your name is {self.assistant_name}, a joyful and helpful assistant."
                    )
                ]
                + _sanitize_messages(state["messages"])
            )
            return {"messages": [response]}

        async def generate(state: MessagesState, config: RunnableConfig):
            """
            Generate the answer using the retrieved context.

            The system prompt is fetched from Langfuse when langfuse_client is
            set, enabling versioning and evaluation in the Langfuse UI.  On
            network failure or when the client is absent, _GENERATE_SYSTEM_PROMPT
            is used as a fallback.  The resolved Langfuse prompt object is
            forwarded as ``langfuse_prompt`` metadata so the Langfuse callback
            handler can link this generation to the correct prompt version.

            Args:
                state (MessagesState): The current state of the assistant.
                config (RunnableConfig): Injected by LangGraph; carries callbacks
                    and session metadata.

            Returns:
                dict: The response messages and context.
            """
            recent_tool_messages = []
            for message in reversed(state["messages"]):
                if message.type == "tool":
                    recent_tool_messages.append(message)
                else:
                    break
            tool_messages = recent_tool_messages[::-1]

            docs_content = "\n\n".join(doc.content for doc in tool_messages)

            lf_prompt = None
            if self.langfuse_client is not None:
                try:
                    lf_prompt = self.langfuse_client.get_prompt(
                        self.generate_prompt_name,
                        cache_ttl_seconds=300,
                    )
                    system_message_content = lf_prompt.compile(context=docs_content)
                except Exception:
                    system_message_content = _GENERATE_SYSTEM_PROMPT.replace(
                        "{{context}}", docs_content
                    )
            else:
                system_message_content = _GENERATE_SYSTEM_PROMPT.replace(
                    "{{context}}", docs_content
                )

            conversation_messages = [
                message
                for message in state["messages"]
                if message.type in ("human", "system")
                or (message.type == "ai" and not message.tool_calls)
            ]
            prompt = [SystemMessage(system_message_content)] + conversation_messages

            # Merge langfuse_prompt into the run config so the callback handler
            # can link this LLM call to the fetched prompt version.
            invoke_config = config
            if lf_prompt is not None:
                invoke_config = {
                    **config,
                    "metadata": {
                        **(config.get("metadata") or {}),
                        "langfuse_prompt": lf_prompt,
                    },
                }

            response = await self.chat_model.ainvoke(prompt, config=invoke_config)
            context = []
            for tool_message in tool_messages:
                context.extend(tool_message.artifact)
            return {"messages": [response], "context_index": {response.id: context}}

        # Graph building
        graph_builder = StateGraph(RAGAssistant.State)
        graph_builder.add_node(query_or_respond)
        tools_node = ToolNode([retrieve], name="retriever_tools")
        graph_builder.add_node(tools_node)
        graph_builder.add_node(generate)

        graph_builder.set_entry_point("query_or_respond")

        graph_builder.add_conditional_edges(
            "query_or_respond",
            tools_condition,
            {END: END, "tools": "retriever_tools"},
        )
        graph_builder.add_edge("retriever_tools", "generate")
        graph_builder.add_edge("generate", END)

        return graph_builder.compile(checkpointer=self.checkpointer, store=self.store)

    async def _bm25_search(self, query: str, k: int) -> list[Document]:
        """
        Full-text search against the document_chunks shadow table using PostgreSQL tsvector.

        Joins the v2 documents table to reconstruct Document objects so the result
        format is identical to vector search output.

        Args:
            query (str): The user query.
            k (int): Maximum number of results to return.

        Returns:
            list[Document]: Documents ordered by BM25 rank (descending).
        """
        sql = text(f"""
            SELECT
                d.langchain_id::text  AS id,
                d.content             AS page_content,
                d.langchain_metadata  AS metadata
            FROM {self.vector_store.get_table_name()} d
            JOIN document_chunks dc ON dc.id = d.langchain_id::text
            WHERE dc.content_tsv @@ plainto_tsquery('spanish', :query)
            ORDER BY ts_rank_cd(dc.content_tsv, plainto_tsquery('spanish', :query)) DESC
            LIMIT :k
        """)
        async with self.db_session_factory() as session:
            result = await session.execute(
                sql,
                {"query": query, "k": k},
            )
            rows = result.fetchall()
        return [
            Document(
                page_content=row.page_content, metadata=row.metadata or {}, id=row.id
            )
            for row in rows
        ]

    @staticmethod
    def _rrf_fusion(
        vector_results: list[tuple[Document, float]],
        bm25_results: list[Document],
        rrf_k: int = 60,
    ) -> list[Document]:
        """
        Merge two ranked document lists using Reciprocal Rank Fusion (RRF).

        Each document receives a score of 1/(rrf_k + rank + 1) from each list it
        appears in; scores are summed and the result is sorted descending.

        Args:
            vector_results: Ranked (Document, similarity_score) pairs from vector search.
            bm25_results: Ranked Documents from BM25 search.
            rrf_k (int): RRF smoothing constant (default 60).

        Returns:
            list[Document]: Deduplicated, fused-score-sorted documents.
        """
        docs_by_id: dict[str, Document] = {}
        rrf_scores: dict[str, float] = {}

        for rank, (doc, _) in enumerate(vector_results):
            doc_id = doc.id or f"v_{rank}"
            docs_by_id[doc_id] = doc
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)

        for rank, doc in enumerate(bm25_results):
            doc_id = doc.id or f"b_{rank}"
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = doc
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)

        sorted_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)
        return [docs_by_id[doc_id] for doc_id in sorted_ids]

    async def invoke(self, message: str, config: RunnableConfig | None = None):
        """
        Asynchronously ask a question and get a response.

        Args:
            message (str): The input message to be processed.
            config (RunnableConfig | None, optional): Configuration options for the request. Defaults to None.

        Returns:
            dict: The response from the assistant.
        """
        state = {"messages": [HumanMessage(content=message)]}
        response = await self.graph.ainvoke(state, config=config)
        return response

    async def stream(self, message: str, config: RunnableConfig | None = None):
        """
        Asynchronously streams responses based on the provided message and configuration.

        Args:
            message (str): The input message to be processed.
            config (RunnableConfig | None, optional): Configuration options for the stream. Defaults to None.

        Yields:
            response: The response generated by the graph's asynchronous stream.
        """
        state = {"messages": [HumanMessage(content=message)]}
        async for response in self.graph.astream(
            state, config=config, stream_mode="messages"
        ):
            yield response

    async def get_context_index(
        self, config: RunnableConfig
    ) -> dict[str, list[Document]]:
        """
        Return the full per-turn context index from the graph state.

        Args:
            config (RunnableConfig): The configuration options for the request.

        Returns:
            dict[str, list[Document]]: Mapping of AI message ID → retrieved documents.
        """
        last_state = (await self.graph.aget_state(config)).values
        return last_state.get("context_index", {})

    async def get_context(
        self, config: RunnableConfig, message_id: str | None = None
    ) -> list[Document]:
        """
        Get retrieved documents from the graph state.

        Args:
            config (RunnableConfig): The configuration options for the request.
            message_id (str | None): When provided, returns only the documents
                retrieved for that specific AI message. When omitted, returns the
                deduplicated union across all conversation turns.

        Returns:
            list[Document]: The list of documents.
        """
        context_index = await self.get_context_index(config)
        if message_id is not None:
            return context_index.get(message_id, [])
        # Union across all turns, deduplicated by document ID
        seen_ids: set[str] = set()
        all_docs: list[Document] = []
        for docs in context_index.values():
            for doc in docs:
                key = doc.id or id(doc)
                if key not in seen_ids:
                    seen_ids.add(key)
                    all_docs.append(doc)
        return all_docs

    async def get_last_message(self, config: RunnableConfig) -> AIMessage:
        """
        Get the last message from the last state.

        Args:
            config (RunnableConfig): The configuration options for the request.

        Returns:
            AIMessage: The last message in the state.
        """
        last_state = (await self.graph.aget_state(config)).values
        return last_state["messages"][-1]

    async def get_message_from_id(
        self, message_id: str, config: RunnableConfig
    ) -> AIMessage:
        """
        Get the message with the specified message ID.

        Args:
            message_id (str): The message ID to retrieve.
            config (RunnableConfig): The configuration options for the request.

        Returns:
            AIMessage: The message with the specified message ID.
        """
        state = (await self.graph.aget_state(config)).values
        for message in state["messages"]:
            if message.id == message_id:
                return message
        raise ValueError(f"Message with ID {message_id} not found.")

    async def get_all_messages(self, config: RunnableConfig) -> list:
        """
        Return all chat-visible messages from the conversation state.
        Includes HumanMessage and AIMessage without tool_calls.
        Excludes ToolMessage and AIMessage with tool_calls (internal retrieval steps).
        """
        state = (await self.graph.aget_state(config)).values
        messages = state.get("messages", [])
        return [
            msg
            for msg in messages
            if msg.type == "human"
            or (msg.type == "ai" and not getattr(msg, "tool_calls", None))
        ]


class ChatSession:
    """
    A class to represent a chat session with the RAG Assistant.
    """

    def __init__(
        self,
        assistant: CompiledStateGraph,
        thread_id: str = None,
        title: Optional[str] = None,
        is_new: bool = False,
    ):
        """
        Initialize the ChatSession.

        Args:
            assistant (CompiledStateGraph): The compiled state graph of the assistant.
            thread_id (str, optional): The thread ID for the session. Defaults to None.
            title (str, optional): The conversation title. Defaults to None.
            is_new (bool, optional): True when the conversation was just created. Defaults to False.
        """
        self.assistant = assistant
        self.thread_id = str(uuid4()) if thread_id is None else thread_id
        self.title = title
        self.is_new = is_new
        self._set_graph_config()

    def _set_graph_config(self):
        """
        Set the graph configuration for the session.
        """
        self.graph_config = {
            "configurable": {
                "thread_id": self.thread_id
                # "user_id": 1234,
            }
        }
        if self.assistant.callback_handler is not None:
            self.graph_config["callbacks"] = [self.assistant.callback_handler]
            self.graph_config["metadata"] = {
                "langfuse_session_id": self.thread_id,
            }

    async def ask(self, message: str) -> tuple[AIMessage, list[AnyUrl], str]:
        """
        Asynchronously ask a question and get a response.

        Args:
            message (str): The input message to be processed.

        Returns:
            tuple: The response message, list of document sources, and run_id (Langfuse trace_id).
        """
        run_id = uuid4()
        config = {**self.graph_config, "run_id": run_id}
        response = await self.assistant.invoke(message, config=config)
        last_message = response["messages"][-1]
        context_index = response.get("context_index", {})
        documents = context_index.get(last_message.id, [])
        return (
            last_message,
            list(set([doc.metadata["source"] for doc in documents])),
            str(run_id),
        )

    async def stream_chunks(self, message: str):
        """
        Yield raw LLM chunks for a message, managing run_id and graph config internally.

        Yields:
            tuple: (AIMessageChunk, metadata) pairs from the LangGraph stream.
        """
        run_id = uuid4()
        config = {**self.graph_config, "run_id": run_id}
        async for chunk, metadata in self.assistant.stream(message, config=config):
            yield chunk, metadata

    async def get_message(self, message_id: Optional[str] = None) -> AIMessage:
        """
        Get the message with the specified message ID.

        Args:
            message_id (Optional[str], optional): The message ID to retrieve. Defaults to None.

        Returns:
            AIMessage: The message with the specified message ID.
        """
        if message_id is not None:
            return await self.assistant.get_message_from_id(
                message_id, self.graph_config
            )
        return await self.assistant.get_last_message(self.graph_config)

    async def get_all_messages(self) -> list:
        """Return all chat-visible messages for this session."""
        return await self.assistant.get_all_messages(self.graph_config)

    async def get_sources_per_message(self) -> dict[str, list[AnyUrl]]:
        """
        Return a mapping of AI message ID → deduplicated source URLs for the
        entire conversation. Reads the graph state once.

        Returns:
            dict[str, list[AnyUrl]]: Mapping of message ID → source URLs.
        """
        context_index = await self.assistant.get_context_index(self.graph_config)
        return {
            msg_id: list(set(doc.metadata["source"] for doc in docs))
            for msg_id, docs in context_index.items()
        }

    async def get_sources(self, message_id: str | None = None) -> list[AnyUrl]:
        """
        Get the sources of the documents retrieved for a conversation turn.

        Args:
            message_id (str | None): When provided, returns sources only for that
                AI message. When omitted, returns the union across all turns.

        Returns:
            list[AnyUrl]: The list of document sources.
        """
        context = await self.assistant.get_context(self.graph_config, message_id=message_id)
        return list(set([doc.metadata["source"] for doc in context]))

    def reset(self):
        """
        Reset the session by generating a new thread ID and updating the graph configuration.
        """
        self.thread_id = str(uuid4())
        self._set_graph_config()
