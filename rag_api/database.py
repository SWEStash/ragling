from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from langchain_postgres import PGVector
from sqlalchemy.ext.asyncio import create_async_engine


from rag_api.config import get_settings
from rag_api.services.ai import embedding_model

engine_db = create_engine(get_settings().DATABASE_URI)

SessionDB = sessionmaker(autocommit=False, autoflush=False, bind=engine_db)

BaseDB = declarative_base()


# Genera 2 tablas en la base de datos: langchain_pg_collection y langchain_pg_embedding
engine_async = create_async_engine(get_settings().DATABASE_URI)
vector_store = PGVector(
    collection_name="documents",
    embeddings=embedding_model,
    connection=engine_async,
    use_jsonb=True
)