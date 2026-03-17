import os

from langchain_community.document_loaders import PyPDFLoader
from tqdm import tqdm

from src.config import PAPERS_DIR


def load_papers(papers_dir: str = PAPERS_DIR):
    """Load all PDFs from the papers directory and return them as Documents."""
    documents = []

    pdf_files = sorted(
        f for f in os.listdir(papers_dir) if f.endswith(".pdf")
    )

    if not pdf_files:
        print(f"No PDFs found in {papers_dir}")
        return documents

    with tqdm(total=len(pdf_files), unit="paper", desc="Loading papers") as pbar:
        for filename in pdf_files:
            filepath = os.path.join(papers_dir, filename)
            loader = PyPDFLoader(filepath)
            docs = loader.load()
            documents.extend(docs)
            pbar.update(1)
            pbar.set_postfix(pages=len(documents))

    print(f"Loaded {len(documents)} total pages from {len(pdf_files)} papers")
    return documents
