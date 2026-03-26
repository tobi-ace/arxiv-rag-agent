# ArXiv RAG Agent

A RAG pipeline that downloads recent AI papers from ArXiv and lets you query them with natural language.

| Part | Article | Link |
|------|---------|------|
| 1 | I built a RAG agent that reads AI papers so I don't have to | [Read on Medium](https://medium.com/@jimohtobi/i-built-a-rag-agent-that-reads-ai-papers-so-i-dont-have-to-b8d9ccb06cc7) |
| 2 | Hybrid search, reranking and conversation memory: upgrading my RAG research agent | [Read on Medium](https://medium.com/@jimohtobi/hybrid-search-reranking-and-conversation-memory-upgrading-my-rag-research-agent-part-2-696bbbe4be9b) |
| ... | | |

Each part has its own frozen branch (`part-1`, `part-2`). Active development is on `main`.

## Quick start

### Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys)

### Setup

```bash
git clone https://github.com/tobi-ace/arxiv-rag-agent.git
cd arxiv-rag-agent
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env  # add your OpenAI API key
```

### Run

```bash
python -m src.main                          # interactive mode
python -m src.main "your question here"     # single question
python -m src.main --reindex                # re-download and re-embed papers
```

On first run the pipeline downloads papers from ArXiv, chunks them, and creates the vector store. Subsequent runs load from disk.

