import os
import re
import sys

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from rich.theme import Theme

from src.chain import RAGPipeline
from src.chunker import chunk_documents
from src.config import CHROMA_PERSIST_DIR, PAPERS_DIR
from src.downloader import download_papers
from src.loader import load_papers, load_summaries
from src.router import classify_query
from src.vectorstore import build_hybrid_retriever, get_vector_store


SUMMARY_COLLECTION = "arxiv_summaries"

_THEME = Theme({
    "banner": "bold cyan",
    "step": "dim cyan",
    "warn": "bold yellow",
    "ok": "bold green",
    "specific": "bold cyan",
    "exploratory": "bold magenta",
    "followup": "bold yellow",
    "muted": "dim",
    "source_title": "bold green",
    "source_link": "bold blue",
})
console = Console(theme=_THEME, highlight=False)

_QUERY_STYLES = {
    "SPECIFIC":    "specific",
    "EXPLORATORY": "exploratory",
    "FOLLOWUP":    "followup",
}


def _print_sources(sources_text: str):
    """Parse and print the Sources block with coloured article names and links."""
    console.print()
    console.print(Rule("[dim]Sources[/dim]", style="dim"))

    blocks = re.findall(
        r'Article:\s*(.+?)\s*\nLink:\s*(https?://\S+)',
        sources_text,
        re.IGNORECASE,
    )

    if blocks:
        for title, url in blocks:
            console.print(f"[muted]Article:[/muted] [source_title]{title.strip()}[/source_title]")
            console.print(f"[muted]Link:[/muted]    [source_link]{url.strip()}[/source_link]")
            console.print()
    else:
        # Fallback: try "- Title (URL)" format
        for line in sources_text.splitlines():
            line = line.strip()
            if not line or line.lower().startswith('sources:'):
                continue
            url_match = re.search(r'(https?://\S+)', line)
            if url_match:
                url = url_match.group(1).rstrip(')')
                title = re.sub(r'^[-\d.]+\s*', '', line.split('(')[0]).strip(' "')
                console.print(f"[muted]Article:[/muted] [source_title]{title}[/source_title]")
                console.print(f"[muted]Link:[/muted]    [source_link]{url}[/source_link]")
                console.print()
            else:
                console.print(f"[muted]{line}[/muted]")


_PUNT_PHRASE = "I don't have enough information"

def _display_answer(answer: str):
    """Print an answer: stream body to stdout, then render sources with rich."""
    marker = "Sources:"
    if marker in answer:
        idx = answer.index(marker)
        body = answer[:idx]
        print(body, end="")
        if _PUNT_PHRASE not in body:
            _print_sources(answer[idx:])
    else:
        print(answer)


def _print_banner():
    text = Text(justify="center")
    text.append("ArXiv RAG Agent", style="bold cyan")
    text.append("  •  AI Research Assistant", style="dim")
    console.print(Panel(text, border_style="cyan", padding=(0, 4)))
    console.print()


def build_pipeline(force_reindex: bool = False):
    """Build the enhanced RAG pipeline with hybrid search, reranking, and routing."""
    if force_reindex:
        import shutil
        shutil.rmtree(CHROMA_PERSIST_DIR, ignore_errors=True)
        console.print("[ok]Cleared existing vector store.[/ok]")

    # Check for papers before touching the vector store so we don't pay
    # the ChromaDB + OpenAI embeddings init cost just to discover nothing is there.
    has_papers = os.path.isdir(PAPERS_DIR) and any(
        f.endswith(".pdf") for f in os.listdir(PAPERS_DIR)
    )
    if not has_papers:
        console.print("[warn]⚠[/warn]  No local papers found — downloading from ArXiv...")
        download_papers()

    documents = load_papers()
    console.print(f"[ok]Loaded [bold]{len(documents)}[/bold] documents[/ok]")

    with console.status("[step]Chunking documents…[/step]", spinner="dots"):
        chunks = chunk_documents(documents)
    console.print(f"[ok]Created [bold]{len(chunks)}[/bold] chunks[/ok]")

    with console.status("[step]Building vector store…[/step]", spinner="dots"):
        try:
            vector_store = get_vector_store(chunks if force_reindex else None)
        except ValueError:
            vector_store = get_vector_store(chunks)
    console.print("[ok]Vector store ready[/ok]")

    with console.status("[step]Building hybrid retriever…[/step]", spinner="dots"):
        vector_retriever, bm25_retriever = build_hybrid_retriever(vector_store, chunks)

    # Build summary store for exploratory queries
    summaries = load_summaries()
    summary_store = None
    if summaries:
        from langchain_chroma import Chroma
        from src.vectorstore import get_embedding_function

        summary_persist = os.path.join(CHROMA_PERSIST_DIR, "summaries")
        with console.status("[step]Loading summary store…[/step]", spinner="dots"):
            if os.path.exists(summary_persist) and os.listdir(summary_persist):
                summary_store = Chroma(
                    collection_name=SUMMARY_COLLECTION,
                    embedding_function=get_embedding_function(),
                    persist_directory=summary_persist,
                )
            else:
                summary_store = Chroma.from_documents(
                    documents=summaries,
                    embedding=get_embedding_function(),
                    collection_name=SUMMARY_COLLECTION,
                    persist_directory=summary_persist,
                )
    pipeline = RAGPipeline(
        vector_store=vector_store,
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
        summary_store=summary_store,
    )
    return pipeline


def interactive_mode(pipeline: RAGPipeline):
    """Run a REPL loop with the enhanced pipeline."""
    console.print()
    console.print(Rule("[bold cyan]Ready[/bold cyan]", style="cyan"))
    console.print(
        "[muted]Commands:[/muted] [bold]quit[/bold] · [bold]clear[/bold] (reset history)",
        justify="center",
    )
    console.print()

    while True:
        try:
            question = console.input("[bold cyan]❯[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[muted]Bye![/muted]")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "end", "stop"):
            console.print("[muted]Bye![/muted]")
            break
        if question.lower() == "clear":
            pipeline.clear_history()
            console.print("[muted]Conversation history cleared.[/muted]\n")
            continue

        query_type = classify_query(question)
        style = _QUERY_STYLES.get(query_type, "bold white")
        console.print(Rule(f"[{style}]{query_type}[/{style}]", style="dim"))
        console.print()

        full = ""
        printed_up_to = 0
        marker = "Sources:"
        for chunk in pipeline.stream(question):
            full += chunk
            if marker not in full:
                new_text = full[printed_up_to:]
                print(new_text, end="", flush=True)
                printed_up_to = len(full)
            else:
                marker_pos = full.index(marker)
                if printed_up_to < marker_pos:
                    print(full[printed_up_to:marker_pos], end="", flush=True)
                    printed_up_to = marker_pos

        sources_text = full[full.index(marker):] if marker in full else ""
        body = full[:full.index(marker)] if marker in full else full
        if sources_text and _PUNT_PHRASE not in body:
            _print_sources(sources_text)
        else:
            print()  # trailing newline if no sources section

        console.print()
        console.print(Rule(style="dim"))
        console.print()


def main():
    _print_banner()

    force_reindex = "--reindex" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--reindex"]

    pipeline = build_pipeline(force_reindex=force_reindex)

    if args:
        question = " ".join(args)
        query_type = classify_query(question)
        style = _QUERY_STYLES.get(query_type, "bold white")
        console.print(Rule(f"[{style}]{query_type}[/{style}]", style="dim"))
        console.print()
        answer = pipeline.query(question)
        _display_answer(answer)
        console.print()
        console.print(Rule(style="dim"))
    else:
        interactive_mode(pipeline)


if __name__ == "__main__":
    main()
