import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise EnvironmentError(
        "OPENAI_API_KEY not found. "
        "Create a .env file in the project root with: OPENAI_API_KEY=sk-..."
    )

# Hugging Face token (optional, for cross-encoder reranker)
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

# ArXiv search
ARXIV_QUERY = (
    "artificial intelligence OR machine learning OR deep learning "
    "OR LLM OR transformer OR neural network "
    "OR RAG OR retrieval augmented generation"
)
MAX_PAPERS = 50

# Papers directory
PAPERS_DIR = os.path.join(os.path.dirname(__file__), "..", "papers")
METADATA_DIR = os.path.join(os.path.dirname(__file__), "..", "paper_metadata")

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

# Hybrid search
BM25_WEIGHT = 0.5
VECTOR_WEIGHT = 0.5

# Reranker
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_TOP_K = 5
