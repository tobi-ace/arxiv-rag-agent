import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def _strip_surrogates(text: str) -> str:
    """Remove lone surrogate characters that can't be encoded as valid UTF-8."""
    return re.sub(r"[\ud800-\udfff]", "", text)


def chunk_documents(documents, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """Split documents into overlapping chunks using RecursiveCharacterTextSplitter."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    for chunk in chunks:
        chunk.page_content = _strip_surrogates(chunk.page_content)
    return chunks
