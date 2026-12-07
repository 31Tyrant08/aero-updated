"""FAISS-backed vector search for document chunks."""

from dataclasses import dataclass
import faiss
import numpy as np

from .chunking import Chunk


@dataclass(frozen=True)
class SearchResult:
    """A chunk returned from vector search."""

    chunk: Chunk
    score: float


class VectorStore:
    """In-memory FAISS index using cosine similarity."""

    def __init__(self, embeddings: np.ndarray, chunks: list[Chunk]) -> None:
        if len(embeddings) != len(chunks) or not chunks:
            raise ValueError("Embeddings and chunks must be non-empty and have matching lengths")
        self.chunks = chunks
        self.embeddings = np.asarray(embeddings, dtype="float32")
        self._chunk_to_index = {chunk: idx for idx, chunk in enumerate(chunks)}
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def get_embeddings(self, results: list[SearchResult]) -> np.ndarray:
        """Return stored embeddings matching the given search results."""
        if not results:
            return np.empty((0, self.embeddings.shape[1]), dtype="float32")
        indices = [self._chunk_to_index[item.chunk] for item in results]
        return self.embeddings[indices]

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[SearchResult]:
        """Return up to top_k chunks ordered by descending similarity."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        scores, indices = self.index.search(query_embedding, min(top_k, len(self.chunks)))
        return [
            SearchResult(self.chunks[index], float(score))
            for score, index in zip(scores[0], indices[0])
            if index != -1
        ]
