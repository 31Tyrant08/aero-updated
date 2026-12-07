"""Tests for deterministic AEOS v1 selection."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.aeos import select_chunks
from src.chunking import Chunk
from src.exact_optimizer import candidates_from_results, evaluate_subset
from src.vector_store import SearchResult


class AEOSTest(unittest.TestCase):
    def test_rejects_redundant_chunk_and_respects_budget(self) -> None:
        results = [
            SearchResult(Chunk("alpha beta gamma delta", "test.txt", 1), 0.90),
            SearchResult(Chunk("alpha beta gamma epsilon", "test.txt", 2), 0.80),
            SearchResult(Chunk("zeta eta theta iota", "test.txt", 3), 0.70),
        ]
        embeddings = np.array(
            [[1.0, 0.0], [0.99, 0.1], [0.0, 1.0]], dtype="float32"
        )

        selection = select_chunks(
            "Which chunks are useful?",
            results,
            embeddings,
            max_words=8,
            redundancy_weight=1.0,
        )

        self.assertEqual([item.chunk.number for item in selection.selected_chunks], [1, 3])
        self.assertEqual(selection.total_words_before, 12)
        self.assertEqual(selection.total_words_after, 8)
        self.assertEqual(selection.diagnostics[1].reason, "rejected_non_positive_utility")
        self.assertGreater(selection.diagnostics[1].redundancy, 0.99)

    def test_empty_retrieved_chunks_returns_empty_selection(self) -> None:
        selection = select_chunks(
            "Which chunks are useful?",
            [],
            np.empty((0, 2), dtype="float32"),
            max_words=120,
            redundancy_weight=0.25,
        )
        self.assertEqual(selection.selected_chunks, [])
        self.assertEqual(selection.diagnostics, [])
        self.assertEqual(selection.total_words_before, 0)
        self.assertEqual(selection.total_words_after, 0)

    def test_three_selected_candidates_match_total_pairwise_objective(self) -> None:
        # Chunks 1 and 2 are orthogonal; Chunk 3 overlaps both (cos ~0.7071 each),
        # so under old max-redundancy it stayed positive (0.70 - 0.8*0.7071 > 0),
        # whereas under total pairwise redundancy its marginal gain is negative.
        # Chunk 4 is orthogonal (selected 3rd), and Chunk 5 partially overlaps all three.
        results = [
            SearchResult(Chunk("alpha one two", "test.txt", 1), 0.90),
            SearchResult(Chunk("beta one two", "test.txt", 2), 0.85),
            SearchResult(Chunk("overlap one two", "test.txt", 3), 0.70),
            SearchResult(Chunk("gamma one two", "test.txt", 4), 0.60),
            SearchResult(Chunk("partial all three", "test.txt", 5), 0.80),
        ]
        embeddings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype="float32",
        )
        redundancy_weight = 0.8

        selection = select_chunks(
            "Select diverse evidence",
            results,
            embeddings,
            max_words=9,
            redundancy_weight=redundancy_weight,
        )

        # Selected: [1, 2, 4] (Chunk 5 had gain 0.80 - 0.8*(2/sqrt(3)) < 0 before 4? No:
        # At step 3 (after 1,2): Chunk 5 has gain 0.80 - 0.8*(2/sqrt(3)) = -0.1238 <= 0;
        # Chunk 3 has gain 0.70 - 0.8*(2/sqrt(2)) = -0.4314 <= 0; Chunk 4 has gain 0.60).
        self.assertEqual([item.chunk.number for item in selection.selected_chunks], [1, 2, 4])
        self.assertEqual(selection.diagnostics[2].reason, "rejected_non_positive_utility")
        self.assertAlmostEqual(selection.diagnostics[2].redundancy, float(np.sqrt(2.0)), places=5)

        # Now allow budget 12 and lower lambda=0.25 so 3+ overlapping chunks are selected,
        # verifying sum(marginal_gain) == exact evaluate_subset utility.
        selection_4 = select_chunks(
            "Select overlapping evidence",
            results,
            embeddings,
            max_words=12,
            redundancy_weight=0.25,
        )
        self.assertGreaterEqual(len(selection_4.selected_chunks), 3)
        selected_set = set(selection_4.selected_chunks)
        candidates = candidates_from_results(results, embeddings)
        selected_candidates = [c for c in candidates if c.result in selected_set]
        exact_utility = evaluate_subset(selected_candidates, 0.25).utility
        sum_marginal = sum(d.utility for d in selection_4.diagnostics if d.selected)
        self.assertAlmostEqual(sum_marginal, exact_utility, places=5)

    def test_selects_highest_marginal_gain_and_tie_breaks_deterministically(self) -> None:
        results = [
            SearchResult(Chunk("first chunk here", "test.txt", 1), 0.90),
            SearchResult(Chunk("near duplicate one", "test.txt", 2), 0.86),
            SearchResult(Chunk("independent piece", "test.txt", 3), 0.65),
            SearchResult(Chunk("tied independent", "test.txt", 4), 0.65),
        ]
        embeddings = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.995, 0.1, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype="float32",
        )
        selection = select_chunks(
            "Marginal gain order",
            results,
            embeddings,
            max_words=5,
            redundancy_weight=0.25,
        )
        # Step 1 picks chunk 1 (3 words). Remaining budget is 2 words, so chunk 3 (2 words)
        # and chunk 4 (2 words) tie at gain 0.65; deterministic tie-break picks chunk 3 first.
        self.assertEqual([item.chunk.number for item in selection.selected_chunks], [1, 3])


if __name__ == "__main__":
    unittest.main()
