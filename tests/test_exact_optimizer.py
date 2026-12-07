"""Tests for the exact AEOS experiment optimizer."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.aeos import select_chunks
from src.chunking import Chunk
from src.exact_optimizer import candidates_from_results, evaluate_subset, optimize_exact
from src.vector_store import SearchResult


def make_candidates():
    results = [
        SearchResult(Chunk("alpha beta gamma delta", "test.txt", 1), 0.80),
        SearchResult(Chunk("alpha beta gamma epsilon", "test.txt", 2), 0.70),
        SearchResult(Chunk("zeta eta theta iota", "test.txt", 3), 0.60),
    ]
    embeddings = np.array(
        [[1.0, 0.0], [0.99, 0.1], [0.0, 1.0]], dtype="float32"
    )
    return results, embeddings, candidates_from_results(results, embeddings)


class ExactOptimizerTest(unittest.TestCase):
    def test_budget_constraint(self) -> None:
        _, _, candidates = make_candidates()
        result = optimize_exact(candidates, max_words=3, redundancy_weight=1.0)
        self.assertEqual(result.selected_candidates, [])
        self.assertEqual(result.breakdown.total_words, 0)

    def test_empty_candidates(self) -> None:
        result = optimize_exact([], max_words=10, redundancy_weight=0.25)
        self.assertEqual(result.selected_candidates, [])
        self.assertEqual(result.breakdown.utility, 0.0)

    def test_exact_optimizer_chooses_best_feasible_subset(self) -> None:
        _, _, candidates = make_candidates()
        result = optimize_exact(candidates, max_words=8, redundancy_weight=1.0)
        self.assertEqual(
            [candidate.result.chunk.number for candidate in result.selected_candidates], [1, 3]
        )
        self.assertAlmostEqual(result.breakdown.utility, 1.40, places=2)

    def test_greedy_exact_comparison(self) -> None:
        results, embeddings, candidates = make_candidates()
        greedy = select_chunks(
            "Which chunks are useful?", results, embeddings, max_words=8, redundancy_weight=1.0
        )
        greedy_candidates = [
            candidate for candidate in candidates if candidate.result in greedy.selected_chunks
        ]
        exact = optimize_exact(candidates, max_words=8, redundancy_weight=1.0)
        self.assertEqual(
            {candidate.result.chunk.number for candidate in greedy_candidates},
            {candidate.result.chunk.number for candidate in exact.selected_candidates},
        )
        self.assertAlmostEqual(
            evaluate_subset(greedy_candidates, 1.0).utility,
            exact.breakdown.utility,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
