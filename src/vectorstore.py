import os

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from src.config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR, EMBEDDING_MODEL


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
        print(f"Loading existing vector store from {CHROMA_PERSIST_DIR}")
        return load_vector_store()

    if chunks is None:
        raise ValueError(
            "No existing vector store found and no chunks provided. "
            "Load and chunk documents first."
        )

    return create_vector_store(chunks)
