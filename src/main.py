"""Terminal entry point for the AERO RAG research pipeline."""

import argparse
from pathlib import Path
import sys

# Support both `python src/main.py` and `python -m src.main`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings
from src.rag_pipeline import RAGPipeline


def main() -> None:
    """Ask a question and print the structured result in a readable form."""
    parser = argparse.ArgumentParser(description="AERO research pipeline")
    parser.add_argument("--question", help="Question to ask. Omit for interactive input.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve.")
    parser.add_argument(
        "--mode",
        choices=("STANDARD_RAG", "AERO_AEOS"),
        help="Defaults to AERO_RAG_MODE or STANDARD_RAG.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory of .txt/.pdf documents to ingest. Defaults to data/.",
    )
    args = parser.parse_args()

    try:
        question = args.question if args.question is not None else input("Ask a question: ").strip()
    except EOFError:
        print("Error: No question was provided.")
        return

    project_root = Path(__file__).resolve().parent.parent
    data_dir = args.data_dir if args.data_dir is not None else project_root / "data"
    try:
        result = RAGPipeline(data_dir, Settings()).ask(
            question, args.top_k, args.mode
        )
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}")
        return

    print(f"\n=== {result.mode} ===")
    print("Retrieved chunks:")
    for rank, chunk in enumerate(result.retrieved_chunks, start=1):
        print(f"\n[{rank}] {chunk.chunk.source} | relevance: {chunk.score:.3f}")
        if result.aeos_diagnostics:
            diagnostic = result.aeos_diagnostics[rank - 1]
            print(
                f"redundancy: {diagnostic.redundancy:.3f} | "
                f"utility: {diagnostic.utility:.3f} | {diagnostic.reason}"
            )
        else:
            print("selected_standard_rag")
        print(chunk.chunk.text)
    print(f"\nInput words: {result.input_word_count}")
    print(f"Selected words: {result.selected_word_count}")
    print(f"Reduction: {result.reduction_percentage:.1f}%")
    print(f"\nAnswer:\n{result.answer}")


if __name__ == "__main__":
    main()
