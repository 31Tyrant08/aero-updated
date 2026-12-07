"""Run STANDARD_RAG and AERO_AEOS on identical retrieval candidates."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.rag_pipeline import PipelineResult, RAGPipeline


def chunk_numbers(result: PipelineResult) -> list[int]:
    """Return stable identifiers for selected chunks."""
    return [item.chunk.number for item in result.selected_chunks]


def print_mode_result(result: PipelineResult) -> None:
    """Print the fields needed to compare one mode."""
    print(f"\n=== {result.mode} ===")
    print(f"Selected chunks: {chunk_numbers(result)}")
    print(f"Input words: {result.input_word_count}")
    print(f"Selected words: {result.selected_word_count}")
    print(f"Reduction: {result.reduction_percentage:.1f}%")
    print(f"Answer:\n{result.answer}")


def main() -> None:
    """Compare the two AERO pipeline modes on the same query and Top-K."""
    parser = argparse.ArgumentParser(description="Compare STANDARD_RAG with AERO_AEOS.")
    parser.add_argument("--query", help="Question to compare. Omit for input.")
    parser.add_argument("--top-k", type=int, default=3, help="Shared number of candidates.")
    args = parser.parse_args()

    try:
        query = args.query if args.query is not None else input("Query: ").strip()
    except EOFError:
        print("Error: No query was provided.")
        return

    try:
        pipeline = RAGPipeline(PROJECT_ROOT / "data", Settings())
        standard = pipeline.ask(query, args.top_k, "STANDARD_RAG")
        aeos = pipeline.ask(query, args.top_k, "AERO_AEOS")
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}")
        return

    retrieved_match = [item.chunk.number for item in standard.retrieved_chunks] == [
        item.chunk.number for item in aeos.retrieved_chunks
    ]
    print("=== AERO MODE COMPARISON ===")
    print(f"Query: {query}")
    print(f"Shared Top-K candidates: {retrieved_match}")
    print_mode_result(standard)
    print_mode_result(aeos)


if __name__ == "__main__":
    main()
