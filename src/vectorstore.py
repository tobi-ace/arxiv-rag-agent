import logging
import os

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from src.config import (
    BM25_WEIGHT,
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    RERANKER_TOP_K,
    RETRIEVER_K,
    VECTOR_WEIGHT,
)

logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

from sentence_transformers import CrossEncoder  # noqa: E402 — after log suppression
_reranker = CrossEncoder(RERANKER_MODEL)


def get_embedding_function():
    """Return the OpenAI embedding function used for both indexing and querying."""
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def create_vector_store(chunks):
    """Create a new ChromaDB vector store from document chunks and persist to disk."""
    embeddings = get_embedding_function()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    print(f"Created vector store with {len(chunks)} chunks at {CHROMA_PERSIST_DIR}")
    return vector_store


def load_vector_store():
    """Load an existing ChromaDB vector store from disk."""
    embeddings = get_embedding_function()
    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    return vector_store


def get_vector_store(chunks=None):
    """Load the vector store from disk, or create it from chunks if it doesn't exist."""
    if os.path.exists(CHROMA_PERSIST_DIR) and os.listdir(CHROMA_PERSIST_DIR):
        return load_vector_store()

    if chunks is None:
        raise ValueError(
            "No existing vector store found and no chunks provided. "
            "Load and chunk documents first."
        )

    return create_vector_store(chunks)


def build_hybrid_retriever(vector_store, chunks):
    """Build and return the vector and BM25 retrievers for use in hybrid search."""
    from langchain_community.retrievers import BM25Retriever

    vector_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_K},
    )

    bm25_retriever = BM25Retriever.from_documents(chunks, k=RETRIEVER_K)

    return vector_retriever, bm25_retriever


def hybrid_retrieve(query, vector_retriever, bm25_retriever):
    """Retrieve documents using both vector and BM25, merge results with weighted scoring."""
    vector_docs = vector_retriever.invoke(query)
    bm25_docs = bm25_retriever.invoke(query)

    # Merge and deduplicate using reciprocal rank fusion
    doc_scores = {}
    doc_map = {}

    for rank, doc in enumerate(vector_docs):
        key = doc.page_content[:200]
        doc_scores[key] = doc_scores.get(key, 0) + VECTOR_WEIGHT / (rank + 1)
        doc_map[key] = doc

    for rank, doc in enumerate(bm25_docs):
        key = doc.page_content[:200]
        doc_scores[key] = doc_scores.get(key, 0) + BM25_WEIGHT / (rank + 1)
        doc_map[key] = doc

    sorted_keys = sorted(doc_scores, key=doc_scores.get, reverse=True)
    merged = [doc_map[k] for k in sorted_keys[:RETRIEVER_K]]
    return merged


def rerank(query, docs):
    """Re-score documents using a cross-encoder model for more accurate ranking."""
    if not docs:
        return docs

    pairs = [(query, doc.page_content) for doc in docs]
    scores = _reranker.predict(pairs)

    scored_docs = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored_docs[:RERANKER_TOP_K]]


def metadata_filter_retrieve(vector_store, query, filters, k=RETRIEVER_K):
    """Retrieve documents from ChromaDB with metadata filters applied."""
    if filters:
        return vector_store.similarity_search(query, k=k, filter=filters)
    return vector_store.similarity_search(query, k=k)
