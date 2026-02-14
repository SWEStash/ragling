from abc import ABC
from datetime import datetime
import json
from typing import Optional
from uuid import uuid4
from langchain_openai.chat_models.base import BaseChatModel
from langfuse.callback import CallbackHandler
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.documents import Document
from pydantic import AnyUrl
from langchain_core.tools import tool
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_postgres.vectorstores import VectorStore
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.runnables.config import RunnableConfig

from rag_api.config import get_settings
from rag_api.services.ai import chat_model
from rag_api.database import vector_store


### *********** LANGGRAPH *********** ###


class RAGAssistant:
    """
    A class to represent a RAG (Retrieval-Augmented Generation) Assistant.
    """

    class State(MessagesState):
        """
        A class to represent the state of the RAG Assistant.
        """
        context: list[Document]  # TODO: reducer para evitar duplicados

    def __init__(
            self, 
            vector_store: VectorStore, 
            chat_model: BaseChatModel, 
            callback_handler: Optional[CallbackHandler] = None,
            score_threshold: float = 0.5
        ):
        """
        Initialize the RAGAssistant.

        Args:
            vector_store (VectorStore): The vector store for document retrieval.
            chat_model (BaseChatModel): The chat model for generating responses.
            callback_handler (Optional[CallbackHandler], optional): The callback handler for tracing. Defaults to None.
            score_threshold (float, optional): The score threshold for document retrieval. Defaults to 0.5.
        """
        self.vector_store = vector_store
        self.chat_model = chat_model
        self.callback_handler = callback_handler
        self.score_threshold = score_threshold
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

            Args:
                query (str): The query string.

            Returns:
                tuple: Serialized documents and the list of retrieved documents.
            """
            retrieved_docs_and_scores = await self.vector_store.asimilarity_search_with_relevance_scores(query, score_threshold=self.score_threshold)
            retrieved_docs = [item[0] for item in retrieved_docs_and_scores]
            serialized = "\n\n".join(
                (f"Source: {doc.metadata}\n" f"Content: {doc.page_content}")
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
            # TODO: Externalizar nombre
            response = await llm_with_tools.ainvoke([SystemMessage("Your name is Asistente, a joyful and helpful assistant.")] + state["messages"])
            return {"messages": [response]}

        async def generate(state: MessagesState):
            """
            Generate the answer using the retrieved context.

            Args:
                state (MessagesState): The current state of the assistant.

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

            # TODO: Externalizar prompt
            docs_content = "\n\n".join(doc.content for doc in tool_messages)
            system_message_content = (
                "You are an assistant for question-answering tasks. "
                "Use the following pieces of retrieved context to answer the question. "
                "If you don't know the answer, just say that you don't know and ask them  "
                "if they wish to rephrase the question or ask another one. "
                "If you need more context, ask for it."
                "\n\n"
                f"{docs_content}"
            )
            conversation_messages = [
                message
                for message in state["messages"]
                if message.type in ("human", "system")
                or (message.type == "ai" and not message.tool_calls)
            ]
            prompt = [SystemMessage(system_message_content)] + conversation_messages

            response = await self.chat_model.ainvoke(prompt)
            context = []
            for tool_message in tool_messages:
                context.extend(tool_message.artifact)
            return {"messages": [response], "context": context}
        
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

        # TODO: persistencia PostgresSaver
        return graph_builder.compile(checkpointer=MemorySaver())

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
        async for response in self.graph.astream(state, config=config, stream_mode="messages"):
            yield response


    def get_context(self, config: RunnableConfig) -> list[Document]:
        """
        Get the context from the last state.

        Args:
            config (RunnableConfig): The configuration options for the request.

        Returns:
            list[Document]: The list of documents in the context.
        """
        last_state = self.graph.get_state(config).values
        return last_state.get("context", [])
    

    def get_last_message(self, config: RunnableConfig) -> AIMessage:
        """
        Get the last message from the last state.

        Args:
            config (RunnableConfig): The configuration options for the request.

        Returns:
            AIMessage: The last message in the state.
        """
        last_state = self.graph.get_state(config).values
        return last_state["messages"][-1]
    
    
    def get_message_from_id(self, message_id: str, config: RunnableConfig) -> AIMessage:
        """
        Get the message with the specified message ID.

        Args:
            message_id (str): The message ID to retrieve.
            config (RunnableConfig): The configuration options for the request.

        Returns:
            AIMessage: The message with the specified message ID.
        """
        state = self.graph.get_state(config).values
        for message in state["messages"]:
            if message.id == message_id:
                return message
        raise ValueError(f"Message with ID {message_id} not found.")


class ChatSession:
    """
    A class to represent a chat session with the RAG Assistant.
    """

    def __init__(self, assistant: CompiledStateGraph, thread_id: str = None):
        """
        Initialize the ChatSession.

        Args:
            assistant (CompiledStateGraph): The compiled state graph of the assistant.
            thread_id (str, optional): The thread ID for the session. Defaults to None.
        """
        self.assistant = assistant
        self.thread_id = str(uuid4()) if thread_id is None else thread_id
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

    async def ask(self, message: str) -> tuple[AIMessage, list[AnyUrl]]:      
        """
        Asynchronously ask a question and get a response.

        Args:
            message (str): The input message to be processed.

        Returns:
            tuple: The response message and the list of document sources.
        """
        response = await self.assistant.invoke(message, config=self.graph_config)
        documents = response.get("context", [])
        return response["messages"][-1], list(set([doc.metadata["source"] for doc in documents]))
    
    @staticmethod
    def _format_stream_event(event_name: str, event_data: str) -> str:
        """
        Format the event for the event stream.

        Args:
            event_name (str): The name of the event.
            event_data (str): The data for the event.

        Returns:
            str: The formatted event for the event stream.
        """
        stream_output = f"event: {event_name}\n"
        data_lines = event_data.split("\n")
        for line in data_lines:
            stream_output += f"data: {line}\n"
        return stream_output + "\n"
    

    async def ask_stream(self, message: str):
        """
        Asynchronously streams responses based on the provided message.

        Args:
            message (str): The input message to be processed.

        Yields:
            str: The response generated by the graph's asynchronous stream.
        """
        message_id = ""
        event_name = "ai_message"
        async for message_chunk, metadata in self.assistant.stream(message, config=self.graph_config):
            if message_chunk.content and message_chunk.type == "AIMessageChunk":
                if message_id == "":
                    message_id = message_chunk.id
                yield self._format_stream_event(event_name, message_chunk.content)

        metadata = {"thread_id": self.thread_id, "message_id": message_id, "created": datetime.now().isoformat()}
        yield self._format_stream_event("metadata", json.dumps(metadata))

        event_data = list(set([doc.metadata["source"] for doc in self.assistant.get_context(self.graph_config)]))
        yield self._format_stream_event("sources", json.dumps(event_data))
    

    def get_message(self, message_id: Optional[str] = None) -> AIMessage:
        """
        Get the message with the specified message ID.

        Args:
            message_id (Optional[str], optional): The message ID to retrieve. Defaults to None.

        Returns:
            AIMessage: The message with the specified message ID.
        """
        if message_id is not None:
            return self.assistant.get_message_from_id(message_id, self.graph_config)
        return self.assistant.get_last_message(self.graph_config)
    

    def get_sources(self) -> list[AnyUrl]:
        """
        Get the sources of the documents in the context.

        Returns:
            list[AnyUrl]: The list of document sources.
        """
        return list(set([doc.metadata["source"] for doc in self.assistant.get_context(self.graph_config)]))
    

    def reset(self):
        """
        Reset the session by generating a new thread ID and updating the graph configuration.
        """
        self.thread_id = str(uuid4())
        self._set_graph_config()



### *********** INSTANCIAS *********** ###
# Langfuse Configuration
tracing_callback_handler = CallbackHandler()
# tracing_callback_handler.auth_check()

assistant = RAGAssistant(
    vector_store=vector_store, 
    chat_model=chat_model, 
    callback_handler=tracing_callback_handler, 
    score_threshold=get_settings().RAG_THRESHOLD_SCORE
)
