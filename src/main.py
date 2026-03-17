import sys

from src.chain import build_rag_chain, query
from src.chunker import chunk_documents
from src.downloader import download_papers
from src.loader import load_papers
from src.vectorstore import get_vector_store


def build_pipeline(force_reindex: bool = False):
    """Build the RAG chain, downloading papers and indexing if needed."""
    if force_reindex:
        import shutil
        from src.config import CHROMA_PERSIST_DIR
        shutil.rmtree(CHROMA_PERSIST_DIR, ignore_errors=True)
        print("Cleared existing vector store.")

    try:
        vector_store = get_vector_store()
    except ValueError:
        print("No existing vector store found. Downloading and indexing papers...")
        download_papers()
        documents = load_papers()
        chunks = chunk_documents(documents)
        vector_store = get_vector_store(chunks)

    chain = build_rag_chain(vector_store)
    return chain


def interactive_mode(chain):
    """Run a REPL loop, passing each question to the RAG chain."""
    print("\nRAG pipeline ready. Ask questions about AI research papers.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "end", "stop"):
            print("Bye!")
            break

        answer = query(chain, question)
        print(f"\nAnswer: {answer}\n")


def main():
    force_reindex = "--reindex" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--reindex"]

    chain = build_pipeline(force_reindex=force_reindex)

    if args:
        # Single query mode
        question = " ".join(args)
        answer = query(chain, question)
        print(f"\n{answer}")
    else:
        # Interactive mode
        interactive_mode(chain)


if __name__ == "__main__":
    main()
