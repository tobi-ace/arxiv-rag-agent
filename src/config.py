import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise EnvironmentError(
        "OPENAI_API_KEY not found. "
        "Create a .env file in the project root with: OPENAI_API_KEY=sk-..."
    )

# ArXiv search
ARXIV_QUERY = (
    "artificial intelligence OR machine learning OR deep learning "
    "OR LLM OR transformer OR neural network "
    "OR RAG OR retrieval augmented generation"
)
MAX_PAPERS = 500

# Papers directory
PAPERS_DIR = os.path.join(os.path.dirname(__file__), "..", "papers")

# Embedding model
EMBEDDING_MODEL = "text-embedding-3-small"

# LLM
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Vector store
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_store")
CHROMA_COLLECTION_NAME = "arxiv_papers"

# Retriever
RETRIEVER_K = 8
