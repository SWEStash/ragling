from langchain_postgres import PGEngine
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker

from rag_api.config import get_settings

engine_db = create_engine(get_settings().DATABASE_URI)
SessionDB = sessionmaker(autocommit=False, autoflush=False, bind=engine_db)

# Async engine — shared by PGVectorStore (v2) and AsyncSessionDB
engine_async = create_async_engine(get_settings().DATABASE_URI)
AsyncSessionDB = async_sessionmaker(
    engine_async, class_=AsyncSession, expire_on_commit=False
)

# PGEngine wraps the async engine for use with PGVectorStore (v2).
# The actual PGVectorStore instance is created in the lifespan and stored in app.state.
pg_engine = PGEngine.from_engine(engine_async)
