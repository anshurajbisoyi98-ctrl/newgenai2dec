"""Split loaded documents into overlapping text chunks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    source: str
    text: str


def chunk_text(text: str, chunk_words: int = 180, overlap_words: int = 30) -> list[str]:
    """Split text into word-based chunks with a small overlap."""
    if chunk_words < 1:
        raise ValueError("chunk_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be between zero and chunk_words - 1")

    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap_words
    return chunks


def split_documents(
    documents: list[tuple[str, str]],
    chunk_words: int = 180,
    overlap_words: int = 30,
) -> list[Chunk]:
    """Split (source, text) documents while preserving each source label."""
    return [
        Chunk(source=source, text=text_chunk)
        for source, text in documents
        for text_chunk in chunk_text(text, chunk_words, overlap_words)
        if text_chunk
    ]
