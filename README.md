# ArXiv RAG Agent

Accompanying code for this [Medium article](https://medium.com/@jimohtobi/i-built-a-rag-agent-that-reads-ai-papers-so-i-dont-have-to-b8d9ccb06cc7).

A RAG (Retrieval-Augmented Generation) pipeline that downloads recent AI papers from ArXiv and lets you query them with natural language. Ask a question, get an answer grounded in actual research papers.

This is Part 1 of a multipart series on building a production-ready RAG research agent.

## What it does

```
Question: What is the latest research on the challenges with using LLMs as judges for evaluating model outputs?
Answer: According to the papers, the main challenges include...
```

The pipeline downloads AI papers from ArXiv as PDFs, chunks and embeds them into a local ChromaDB vector store, and uses `gpt-4o-mini` to generate answers grounded in the actual papers.

## Architecture

```
ArXiv API → PDF Download → PyPDFLoader → RecursiveCharacterTextSplitter → OpenAI Embeddings → ChromaDB
                                                                                                   ↓
User Question → Retriever → Prompt Template → gpt-4o-mini → Answer
```

## Quick start

### Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys)

### Setup

```bash
# Clone the repo
git clone https://github.com/tobi-ace/arxiv-rag-agent.git
cd arxiv-rag-agent

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Add your API key
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### Run

```bash
# Interactive mode
python -m src.main

# Single question
python -m src.main "What evaluation metrics are used for RAG?"

# Force re-index (re-download and re-embed papers)
python -m src.main --reindex
```

On the first run, the pipeline will download papers from ArXiv, load the PDFs, chunk them, and create the vector store. Subsequent runs load the persisted store from disk.

## Article

[Link](https://medium.com/@jimohtobi/i-built-a-rag-agent-that-reads-ai-papers-so-i-dont-have-to-b8d9ccb06cc7)

