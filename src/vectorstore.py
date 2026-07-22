from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

from src.config import settings

# Obtenemos los embedidos de OpenAI con la Key
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.OPENAI_API_KEY,
    )

# Simplemente obtenemos el PgVector 
def get_vector_store() -> PGVector:
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=settings.COLLECTION_NAME,
        connection=settings.CONNECTION_STRING,
        use_jsonb=True,
    )
