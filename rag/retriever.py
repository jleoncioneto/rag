"""Ondas 2 e 4 - Embeddings (OpenAI) + Chroma em memória + busca semântica."""
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from rag import config


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY)


def build_vectorstore(chunks: list[Document]) -> Chroma:
    """Cria a coleção Chroma só em memória (sem persist_directory).

    Ela existe enquanto o processo do Streamlit estiver rodando; ao parar o app,
    tudo é descartado, como pede o SPEC.
    """
    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        ids=[c.metadata["chunk_id"] for c in chunks],
        collection_name=config.CHROMA_COLLECTION,
        collection_metadata={"hnsw:space": "cosine"},
    )


def search(store: Chroma, question: str, k: int = config.TOP_K) -> list[tuple[Document, float]]:
    """Retorna os K chunks mais similares com a similaridade de cosseno (0 a 1)."""
    results = store.similarity_search_with_score(question, k=k)
    # Com hnsw:space=cosine o Chroma devolve distância = 1 - similaridade
    return [(doc, 1 - distance) for doc, distance in results]
