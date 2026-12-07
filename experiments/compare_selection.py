"""Compare greedy AEOS with exact subset selection on retrieved chunks."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.aeos import select_chunks
from src.config import Settings
from src.exact_optimizer import candidates_from_results, evaluate_subset, optimize_exact
from src.rag_pipeline import RAGPipeline


def print_selection(label: str, candidates, breakdown) -> None:
    """Print a compact, comparable selection report."""
    print(f"\n=== {label} ===")
    if not candidates:
        print("Selected chunks: none")
    else:
        print("Selected chunks:")
        for candidate in candidates:
            print(
                f"- Chunk {candidate.result.chunk.number} "
                f"({candidate.result.chunk.source}), relevance {candidate.relevance:.3f}, "
                f"words {candidate.word_cost}"
            )
    print(f"Utility: {breakdown.utility:.3f}")
    print(f"Relevance contribution: {breakdown.relevance_contribution:.3f}")
    print(f"Redundancy penalty: {breakdown.redundancy_penalty:.3f}")
    print(f"Total words: {breakdown.total_words}")


def main() -> None:
    """Run greedy and exact selection over the same FAISS candidates."""
    parser = argparse.ArgumentParser(description="Compare AEOS greedy and exact selection.")
    parser.add_argument("--query", help="Question to retrieve against. Omit for input.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of candidate chunks.")
    args = parser.parse_args()

    try:
        query = args.query if args.query is not None else input("Query: ").strip()
    except EOFError:
        print("Error: No query was provided.")
        return

    settings = Settings()
    try:
        pipeline = RAGPipeline(PROJECT_ROOT / "data", settings)
        retrieved = pipeline.store.search(pipeline.embedder.encode([query]), args.top_k)
        embeddings = pipeline.embedder.encode([item.chunk.text for item in retrieved])
        candidates = candidates_from_results(retrieved, embeddings)
        greedy = select_chunks(
            query,
            retrieved,
            embeddings,
            settings.aeos_max_words,
            settings.aeos_redundancy_weight,
        )
        greedy_candidates = [
            candidate for candidate in candidates if candidate.result in greedy.selected_chunks
        ]
        greedy_breakdown = evaluate_subset(
            greedy_candidates, settings.aeos_redundancy_weight
        )
        exact = optimize_exact(
            candidates, settings.aeos_max_words, settings.aeos_redundancy_weight
        )
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}")
        return

    print("=== AEOS SELECTION COMPARISON ===")
    print(f"Query: {query}")
    print(f"Candidate chunks: {len(candidates)}")
    print(f"Maximum word budget: {settings.aeos_max_words}")
    print_selection("GREEDY_AEOS", greedy_candidates, greedy_breakdown)
    print_selection("EXACT_AEOS", exact.selected_candidates, exact.breakdown)
    greedy_ids = {candidate.result.chunk.number for candidate in greedy_candidates}
    exact_ids = {candidate.result.chunk.number for candidate in exact.selected_candidates}
    print(f"\nGreedy matches exact: {greedy_ids == exact_ids}")


if __name__ == "__main__":
    main()
