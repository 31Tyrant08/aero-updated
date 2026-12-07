"""Controlled synthetic benchmark for greedy versus exact AEOS selection."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.aeos import select_chunks
from src.chunking import Chunk
from src.exact_optimizer import candidates_from_results, evaluate_subset, optimize_exact
from src.vector_store import SearchResult


REDUNDANCY_WEIGHT = 0.25


@dataclass(frozen=True)
class BenchmarkCase:
    """A controlled candidate set for comparing selection strategies."""

    name: str
    description: str
    max_words: int
    results: list[SearchResult]
    embeddings: np.ndarray


def build_cases() -> list[BenchmarkCase]:
    """Return deterministic cases with duplicates, complements, and cost trade-offs."""
    duplicate_results = [
        SearchResult(Chunk("primary supports claim now", "synthetic", 1), 0.90),
        SearchResult(Chunk("duplicate supports claim now", "synthetic", 2), 0.86),
        SearchResult(Chunk("independent adds new evidence", "synthetic", 3), 0.65),
        SearchResult(Chunk("short note", "synthetic", 4), 0.20),
    ]
    duplicate_embeddings = np.array(
        [[1.0, 0.0, 0.0], [0.995, 0.10, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype="float32",
    )

    budget_results = [
        SearchResult(Chunk("long top ranked evidence here", "synthetic", 1), 0.92),
        SearchResult(Chunk("compact evidence one now", "synthetic", 2), 0.66),
        SearchResult(Chunk("compact evidence two now", "synthetic", 3), 0.65),
    ]
    budget_embeddings = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype="float32"
    )

    aligned_results = [
        SearchResult(Chunk("relevant independent evidence now", "synthetic", 1), 0.80),
        SearchResult(Chunk("second independent evidence now", "synthetic", 2), 0.70),
        SearchResult(Chunk("near duplicate lower evidence", "synthetic", 3), 0.30),
    ]
    aligned_embeddings = np.array(
        [[1.0, 0.0], [0.0, 1.0], [0.99, 0.1]], dtype="float32"
    )

    return [
        BenchmarkCase(
            "duplicate-versus-complement",
            "Two highly relevant near-duplicates compete with an independent chunk.",
            8,
            duplicate_results,
            duplicate_embeddings,
        ),
        BenchmarkCase(
            "individual-ranking-versus-budget",
            "One long top-ranked chunk blocks two complementary compact chunks.",
            8,
            budget_results,
            budget_embeddings,
        ),
        BenchmarkCase(
            "aligned-selection",
            "Greedy and exact should both keep the two independent chunks.",
            8,
            aligned_results,
            aligned_embeddings,
        ),
    ]


def run_case(case: BenchmarkCase):
    """Run both strategies and return comparable selection results."""
    candidates = candidates_from_results(case.results, case.embeddings)
    greedy = select_chunks(
        case.name,
        case.results,
        case.embeddings,
        case.max_words,
        REDUNDANCY_WEIGHT,
    )
    greedy_candidates = [
        candidate for candidate in candidates if candidate.result in greedy.selected_chunks
    ]
    greedy_breakdown = evaluate_subset(greedy_candidates, REDUNDANCY_WEIGHT)
    exact = optimize_exact(candidates, case.max_words, REDUNDANCY_WEIGHT)
    return greedy_candidates, greedy_breakdown, exact


def report(label: str, candidates, breakdown) -> None:
    """Print selected chunks and an explained utility breakdown."""
    selected = [candidate.result.chunk.number for candidate in candidates]
    print(f"  {label} selected chunks: {selected or 'none'}")
    print(f"  {label} total words: {breakdown.total_words}")
    print(f"  {label} relevance sum: {breakdown.relevance_contribution:.3f}")
    print(f"  {label} redundancy penalty: {breakdown.redundancy_penalty:.3f}")
    print(f"  {label} final utility: {breakdown.utility:.3f}")


def main() -> None:
    """Run all controlled AEOS benchmark cases."""
    print("=== AEOS SYNTHETIC BENCHMARK ===")
    print(f"Fixed redundancy weight: {REDUNDANCY_WEIGHT}")
    for case in build_cases():
        greedy_candidates, greedy_breakdown, exact = run_case(case)
        greedy_ids = {candidate.result.chunk.number for candidate in greedy_candidates}
        exact_ids = {candidate.result.chunk.number for candidate in exact.selected_candidates}
        print(f"\nCase: {case.name}")
        print(case.description)
        print(f"Strict word budget: {case.max_words}")
        report("GREEDY_AEOS", greedy_candidates, greedy_breakdown)
        report("EXACT_AEOS", exact.selected_candidates, exact.breakdown)
        print(f"  Greedy matches exact: {greedy_ids == exact_ids}")


if __name__ == "__main__":
    main()

