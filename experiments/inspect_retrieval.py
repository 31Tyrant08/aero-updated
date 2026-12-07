"""Inspect standard FAISS retrieval used by the AERO RAG baseline."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import split_documents
from src.config import Settings
from src.document_loader import load_text_documents
from src.embeddings import Embedder
from src.vector_store import VectorStore


def main() -> None:
    """Retrieve and display diagnostic information for a query."""
    parser = argparse.ArgumentParser(description="Inspect standard RAG retrieval.")
    parser.add_argument("--query", help="Question to retrieve against. Omit for input.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to show.")
    args = parser.parse_args()

    try:
        query = args.query if args.query is not None else input("Query: ").strip()
    except EOFError:
        print("Error: No query was provided.")
        return

    try:
        documents = load_text_documents(PROJECT_ROOT / "data")
        chunks = split_documents(documents)
        embedder = Embedder(Settings().embedding_model)
        store = VectorStore(embedder.encode([chunk.text for chunk in chunks]), chunks)
        results = store.search(embedder.encode([query]), args.top_k)
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}")
        return

    print("\n=== STANDARD RAG RETRIEVAL ===")
    print(f"Query: {query}")
    print(f"Top-K requested: {args.top_k}")
    print("Length unit: whitespace-separated words")
    for rank, result in enumerate(results, start=1):
        word_count = len(result.chunk.text.split())
        print(f"\nRank {rank}")
        print(f"Source: {result.chunk.source}")
        print(f"Similarity score (cosine): {result.score:.3f}")
        print(f"Word length: {word_count}")
        print(f"Chunk: {result.chunk.text}")


if __name__ == "__main__":
    main()
