from fastapi import HTTPException, status
from sqlalchemy.orm.session import Session
from typing import Generator
from langchain_postgres.vectorstores import VectorStore

from rag_api.database import SessionDB, vector_store
from rag_api.models.chat import CompletionInput
from rag_api.services.chat import ChatSession, assistant

### *********** DATABASES *********** ###


def get_db() -> Generator[Session, None, None]:
    db = SessionDB()
    try:
        yield db
    finally:
        db.close()

def get_vector_store() -> VectorStore:
   return vector_store


### *********** AI SERVICES *********** ###
# TODO: Clean up old sessions
# TODO: Guardar sesiones en la base de datos
chat_sessions = {}
def get_chat_session(input: CompletionInput) -> ChatSession:
    if input.thread_id in chat_sessions:
        return chat_sessions[input.thread_id]
    
    chat_session = ChatSession(assistant=assistant, thread_id=input.thread_id)
    chat_sessions[chat_session.thread_id] = chat_session

    return chat_session


def get_chat_session_by_id(thread_id: str) -> ChatSession:
    if thread_id in chat_sessions:
        return chat_sessions[thread_id]
    
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Thread Id {thread_id} not found")


def list_chat_sessions() -> list[ChatSession]: 
    return chat_sessions.values()