"""Unit tests for BEAM_AEOS, SWAP_AEOS, and selection-only search-gap scaling."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.evaluation.search_gap_scaling import run_search_gap_scaling
from src.aeos import select_chunks
from src.chunking import Chunk
from src.exact_optimizer import candidates_from_results, evaluate_subset, optimize_exact
from src.search_optimizers import beam_search_aeos, swap_search_aeos
from src.vector_store import SearchResult


class SearchOptimizersTest(unittest.TestCase):
    def test_beam_solves_knapsack_tradeoff_over_greedy(self) -> None:
        # Chunk 1 (5w, 0.92) blocks [2, 3] (4w each, 0.66 & 0.65) in greedy,
        # while Beam (width >= 2) finds [2, 3] (1.310).
        results = [
            SearchResult(Chunk("long top ranked evidence here", "d1", 1), 0.92),
            SearchResult(Chunk("compact evidence one now", "d2", 2), 0.66),
            SearchResult(Chunk("compact evidence two now", "d3", 3), 0.65),
        ]
        embeddings = np.eye(3, dtype="float32")
        candidates = candidates_from_results(results, embeddings)

        greedy = select_chunks("q", results, embeddings, max_words=8, redundancy_weight=0.25)
        beam = beam_search_aeos(candidates, max_words=8, redundancy_weight=0.25, beam_width=4)
        exact = optimize_exact(candidates, max_words=8, redundancy_weight=0.25)

        self.assertEqual([c.chunk.number for c in greedy.selected_chunks], [1])
        self.assertEqual([c.result.chunk.number for c in beam.selected_candidates], [2, 3])
        self.assertEqual(
            [c.result.chunk.number for c in beam.selected_candidates],
            [c.result.chunk.number for c in exact.selected_candidates],
        )
        self.assertAlmostEqual(beam.breakdown.utility, exact.breakdown.utility, places=6)
        self.assertLessEqual(beam.breakdown.total_words, 8)
        self.assertGreater(beam.diagnostics["states_evaluated"], 1)

    def test_swap_improves_greedy_via_one_for_one_swap(self) -> None:
        # Greedy picks chunk 1 (0.90), then chunk 2 (0.80, orthogonal to 1 -> gain 0.80),
        # leaving 4 words used out of 6.Wait: make chunk 2 (3w) and chunk 3 (3w) compete
        # when chunk 1 (3w) + chunk 2 (3w) = 6w leaves chunk 3 blocked:
        # Suppose Chunk 1 (3w, 0.90, [1,0]), Chunk 2 (3w, 0.85, [0.4, 0.9165]),
        # Chunk 3 (3w, 0.84, [0, 1]), Chunk 4 (3w, 0.82, [0, 1])?
        # Wait: at step 2 with max_words=6: Greedy picks 1, then 2 vs 3:
        # Let Chunk 1 (3w, 0.90, [1,0,0]), Chunk 2 (3w, 0.80, [0,1,0]),
        # Chunk 3 (3w, 0.78, [0,0,1]), Chunk 4 (3w, 0.75, [0.9,0,0]).
        # With max_words=9: Greedy picks 1 (0.90), 2 (0.80), 3 (0.78)? That's already optimal!
        # How does Greedy make a 1-for-1 swap mistake?
        # Step 1 picks 1 (0.90, [1,0,0]). Step 2 picks 2 (0.80, [0,1,0]).
        # Wait: if Chunk 3 has high overlap with 1 AND 2? No, what if Chunk 1 (0.90, [1,0,0])
        # overlaps Chunk 2 (0.85, [0.9, 0.4359, 0]) AND Chunk 3 (0.84, [0, 1, 0]) AND Chunk 4 (0.83, [0, 0, 1])?
        # At Step 1: Greedy picks 1 (0.90). Step 2: 3 (0.84) beats 2. Step 3: 4 (0.83).
        # Instead, make Chunk 2 and Chunk 3 orthogonal to EACH OTHER, both overlapping Chunk 1 slightly:
        # Chunk 1: rel 0.90, [1, 0, 0] (3w)
        # Chunk 2: rel 0.72, [0.6, 0.8, 0] (3w) -> sim(1,2)=0.6
        # Chunk 3: rel 0.71, [0.6, 0, 0.8] (3w) -> sim(1,3)=0.6, sim(2,3)=0.36
        # With lambda=1.0, max_words=6:
        # Step 1: Greedy picks Chunk 1 (0.90).
        # Step 2: Chunk 2 gain = 0.72 - 0.6 = 0.12; Chunk 3 gain = 0.71 - 0.6 = 0.11.
        # Greedy picks [1, 2], U([1,2]) = 0.90 + 0.72 - 0.6 = 1.02.
        # Meanwhile U([2, 3]) = 0.72 + 0.71 - 0.36 = 1.07 > 1.02!!
        # Swapping 1 out for 3 in gives [2, 3] with +0.05 gain!!
        results = [
            SearchResult(Chunk("one two three", "d1", 1), 0.90),
            SearchResult(Chunk("four five six", "d2", 2), 0.72),
            SearchResult(Chunk("seven eight nine", "d3", 3), 0.71),
        ]
        embeddings = np.array(
            [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.6, 0.0, 0.8]],
            dtype="float32",
        )
        candidates = candidates_from_results(results, embeddings)

        greedy = select_chunks("q", results, embeddings, max_words=6, redundancy_weight=1.0)
        swap = swap_search_aeos(candidates, max_words=6, redundancy_weight=1.0)
        exact = optimize_exact(candidates, max_words=6, redundancy_weight=1.0)

        self.assertEqual([c.chunk.number for c in greedy.selected_chunks], [1, 2])
        self.assertEqual([c.result.chunk.number for c in swap.selected_candidates], [2, 3])
        self.assertEqual(swap.diagnostics["swaps_performed"], 1)
        self.assertTrue(swap.diagnostics["converged"])
        self.assertGreater(swap.breakdown.utility, swap.diagnostics["initial_utility"])
        self.assertAlmostEqual(swap.breakdown.utility, exact.breakdown.utility, places=6)
        self.assertLessEqual(swap.breakdown.total_words, 6)

    def test_determinism_tie_breaking_and_edge_cases(self) -> None:
        # Empty candidates
        beam_empty = beam_search_aeos([], max_words=10, redundancy_weight=0.25, beam_width=4)
        swap_empty = swap_search_aeos([], max_words=10, redundancy_weight=0.25)
        self.assertEqual(beam_empty.selected_candidates, [])
        self.assertEqual(swap_empty.selected_candidates, [])
        self.assertEqual(beam_empty.breakdown.utility, 0.0)
        self.assertEqual(swap_empty.breakdown.utility, 0.0)

        # Budget smaller than every chunk -> empty feasible selection
        results = [
            SearchResult(Chunk("one two three four", "d1", 1), 0.80),
            SearchResult(Chunk("five six seven eight", "d2", 2), 0.80),
        ]
        embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
        candidates = candidates_from_results(results, embeddings)
        self.assertEqual(beam_search_aeos(candidates, max_words=3).selected_candidates, [])
        self.assertEqual(swap_search_aeos(candidates, max_words=3).selected_candidates, [])

        # Deterministic tie-breaking when equal utility
        b1 = beam_search_aeos(candidates, max_words=4, redundancy_weight=0.25, beam_width=1)
        b2 = beam_search_aeos(candidates, max_words=4, redundancy_weight=0.25, beam_width=1)
        self.assertEqual([c.result.chunk.number for c in b1.selected_candidates], [1])
        self.assertEqual(b1.selected_candidates, b2.selected_candidates)

        # Validation errors
        with self.assertRaises(ValueError):
            beam_search_aeos(candidates, max_words=0)
        with self.assertRaises(ValueError):
            beam_search_aeos(candidates, max_words=5, beam_width=0)
        with self.assertRaises(ValueError):
            swap_search_aeos(candidates, max_words=5, redundancy_weight=-0.1)

        # Zero embedding rejected
        bad_cands = candidates_from_results(
            [SearchResult(Chunk("zero vec", "d", 1), 0.5)],
            np.array([[0.0, 0.0]], dtype="float32"),
        )
        with self.assertRaises(ValueError):
            beam_search_aeos(bad_cands, max_words=5)
        with self.assertRaises(ValueError):
            swap_search_aeos(bad_cands, max_words=5)

    def test_search_gap_scaling_uses_shared_pool_without_llm(self) -> None:
        dataset_payload = {
            "name": "Scaling Mini",
            "examples": [
                {
                    "example_id": "q1",
                    "question": "Which compact facts?",
                    "reference_answer": "Compact facts",
                    "supporting_facts": [
                        {"title": "DocB", "sent_idx": 0, "text": "Compact evidence one now."},
                        {"title": "DocC", "sent_idx": 0, "text": "Compact evidence two now."},
                    ],
                    "context_paragraphs": [
                        {"title": "DocA", "text": "Long top ranked evidence here."},
                        {"title": "DocB", "text": "Compact evidence one now."},
                        {"title": "DocC", "text": "Compact evidence two now."},
                    ],
                }
            ],
        }

        class _MockEmbedder:
            def __init__(self, _model_name: str) -> None:
                self.calls = 0

            def encode(self, texts: list[str]) -> np.ndarray:
                self.calls += 1
                if len(texts) == 1:
                    return np.array([[1.0, 0.0, 0.0]], dtype="float32")
                return np.array(
                    [
                        [0.92, 0.39192, 0.0],
                        [0.66, 0.0, 0.75127],
                        [0.65, -0.75993, 0.0],
                    ],
                    dtype="float32",
                )

        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_path = Path(tmp_dir) / "ds.json"
            ds_path.write_text(json.dumps(dataset_payload), encoding="utf-8")

            with (
                patch("experiments.evaluation.search_gap_scaling.Embedder", _MockEmbedder),
                patch("src.llm.generate_answer", side_effect=AssertionError("LLM must not be called")),
            ):
                report = run_search_gap_scaling(
                    ds_path,
                    k_values=(2, 3),
                    max_words=8,
                    redundancy_weight=0.25,
                    beam_width=4,
                )

        self.assertTrue(report["selection_only"])
        run_k3 = report["runs_by_k"]["3"][0]
        self.assertEqual(run_k3["retrieved_chunk_ids"], [1, 2, 3])
        self.assertEqual(run_k3["GREEDY_AEOS"]["selected_chunk_ids"], [1])
        self.assertEqual(run_k3["BEAM_AEOS"]["selected_chunk_ids"], [2, 3])
        self.assertEqual(run_k3["EXACT_AEOS"]["selected_chunk_ids"], [2, 3])
        self.assertGreater(run_k3["utility_gaps"]["GREEDY_AEOS"], 0.0)
        self.assertAlmostEqual(run_k3["utility_gaps"]["BEAM_AEOS"], 0.0, places=6)
        self.assertEqual(run_k3["BEAM_AEOS"]["supporting_pair_recall"], 1.0)
        self.assertEqual(run_k3["BEAM_AEOS"]["supporting_paragraph_recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
