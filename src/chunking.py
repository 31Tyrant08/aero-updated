"""Simple word-based document chunking."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """A searchable piece of a document."""

    text: str
    source: str
    number: int


def split_documents(
    documents: list[tuple[str, str]], chunk_size: int = 80, overlap: int = 20
) -> list[Chunk]:
    """Split documents into overlapping chunks measured in words."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than it")

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for source, document in documents:
        words = document.split()
        for start in range(0, len(words), step):
            part = words[start : start + chunk_size]
            if part:
                chunks.append(Chunk(" ".join(part), source, len(chunks) + 1))
            if start + chunk_size >= len(words):
                break
    return chunks
