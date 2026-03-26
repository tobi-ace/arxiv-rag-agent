import json
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from rich.progress import Progress, BarColumn, TextColumn, TimeRemainingColumn, MofNCompleteColumn

from src.config import METADATA_DIR, PAPERS_DIR


def _load_paper_metadata(paper_id: str, metadata_dir: str = METADATA_DIR):
    """Load the JSON metadata sidecar for a paper."""
    meta_path = os.path.join(metadata_dir, f"{paper_id}.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            return json.load(f)
    return {}


def load_papers(papers_dir: str = PAPERS_DIR, metadata_dir: str = METADATA_DIR):
    """Load all PDFs from the papers directory and return them as Documents with rich metadata."""
    documents = []

    pdf_files = sorted(
        f for f in os.listdir(papers_dir) if f.endswith(".pdf")
    )

    if not pdf_files:
        print(f"No PDFs found in {papers_dir}")
        return documents

    with Progress(
        TextColumn("[cyan]Loading papers[/cyan]"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        TextColumn("[dim]{task.fields[pages]} pages[/dim]"),
        transient=False,
    ) as progress:
        task = progress.add_task("loading", total=len(pdf_files), pages=0)
        for filename in pdf_files:
            filepath = os.path.join(papers_dir, filename)
            paper_id = filename.replace(".pdf", "")
            paper_meta = _load_paper_metadata(paper_id, metadata_dir)

            loader = PyPDFLoader(filepath)
            docs = loader.load()

            # Attach rich metadata to each page document
            for doc in docs:
                doc.metadata.update({
                    "arxiv_id": paper_meta.get("arxiv_id", paper_id),
                    "title": paper_meta.get("title", ""),
                    "authors": ", ".join(paper_meta.get("authors", [])),
                    "abstract": paper_meta.get("abstract", ""),
                    "published": paper_meta.get("published", ""),
                    "url": paper_meta.get("url", ""),
                    "categories": ", ".join(paper_meta.get("categories", [])),
                })

            documents.extend(docs)
            progress.update(task, advance=1, pages=len(documents))

    return documents


def load_summaries(metadata_dir: str = METADATA_DIR):
    """Load paper abstracts as summary Documents for document-level retrieval."""
    summaries = []
    if not os.path.exists(metadata_dir):
        return summaries

    meta_files = sorted(f for f in os.listdir(metadata_dir) if f.endswith(".json"))

    for filename in meta_files:
        filepath = os.path.join(metadata_dir, filename)
        with open(filepath) as f:
            meta = json.load(f)

        summary_doc = Document(
            page_content=f"Title: {meta.get('title', '')}\n\nAbstract: {meta.get('abstract', '')}",
            metadata={
                "arxiv_id": meta.get("arxiv_id", ""),
                "title": meta.get("title", ""),
                "authors": ", ".join(meta.get("authors", [])),
                "abstract": meta.get("abstract", ""),
                "published": meta.get("published", ""),
                "url": meta.get("url", ""),
                "categories": ", ".join(meta.get("categories", [])),
                "doc_type": "summary",
            },
        )
        summaries.append(summary_doc)

    return summaries
