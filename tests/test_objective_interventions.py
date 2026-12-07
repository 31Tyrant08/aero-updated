"""Unit tests for SENTENCE_AEOS, COVERAGE_AEOS, and objective_gap_eval.py."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.evaluation.objective_gap_eval import run_objective_gap_evaluation
from src.aeos import select_chunks
from src.chunking import Chunk
from src.coverage_aeos import evaluate_coverage_subset, select_chunks_coverage
from src.exact_optimizer import candidates_from_results
from src.sentence_aeos import (
    build_sentence_candidates,
    select_sentence_aeos,
    split_paragraph_sentences,
)
from src.vector_store import SearchResult


class _FixedMapEmbedder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([self.mapping[t] for t in texts], dtype="float32")


class ObjectiveInterventionsTest(unittest.TestCase):
    def test_sentence_splitting_and_original_provenance_preserved(self) -> None:
        paragraph = (
            "Dr. Edward Davis Wood Jr. directed low-budget films. "
            "He worked with C. Robert Cargill in 1959. "
            "His later film won awards (est. 1962). "
            "Final sentence stays separate."
        )
        sents = split_paragraph_sentences(paragraph)
        self.assertEqual(len(sents), 4)
        self.assertIn("Jr.", sents[0])
        self.assertIn("C. Robert", sents[1])
        self.assertIn("est. 1962", sents[2])

        # Suppose only a tail chunk from DocA was retrieved; provenance must map back to original sent_idx 0..3.
        retrieved = [SearchResult(Chunk("His later film won awards (est. 1962).", "DocA", 2), 0.70)]
        mapping = {
            sents[0]: [0.1, 0.9, 0.0],
            sents[1]: [0.2, 0.8, 0.0],
            sents[2]: [0.9, 0.1, 0.0],
            sents[3]: [0.8, 0.0, 0.6],
        }
        candidates = build_sentence_candidates(
            np.array([1.0, 0.0, 0.0], dtype="float32"),
            retrieved,
            _FixedMapEmbedder(mapping),
            paragraphs_by_title={"DocA": paragraph},
        )
        self.assertEqual(len(candidates), 4)
        by_idx = {c.sent_idx: c for c in candidates}
        self.assertEqual(set(by_idx), {0, 1, 2, 3})
        self.assertEqual(by_idx[2].source, "DocA")
        self.assertEqual(by_idx[2].text, sents[2])

        # Enforce budget feasibility strictly
        sel = select_sentence_aeos("query", candidates, max_words=10, redundancy_weight=0.25)
        self.assertLessEqual(sel.total_words_after, 10)
        self.assertGreaterEqual(len(sel.selected_sentences), 1)
        self.assertTrue(all(s.source == "DocA" for s in sel.selected_sentences))

    def test_coverage_aeos_rewards_distinct_sources_and_respects_budget(self) -> None:
        # Chunk 1 & 2 share source "DocA" (high relevance, 4w each); Chunk 3 is from "DocB" (4w)
        # and has some similarity with Chunk 1 so standard greedy penalizes it, while coverage_weight=0.4
        # rewards covering a distinct second source DocB.
        results = [
            SearchResult(Chunk("alpha beta gamma delta", "DocA", 1), 0.90),
            SearchResult(Chunk("epsilon zeta eta theta", "DocA", 2), 0.60),
            SearchResult(Chunk("iota kappa lambda mu", "DocB", 3), 0.55),
        ]
        embeddings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.2, 0.9798, 0.0],
                [0.5, 0.0, 0.8660],
            ],
            dtype="float32",
        )

        # Standard Greedy (gamma=0) picks DocA chunk 2 (0.60 - 0.25*0.2 = 0.55 > 0.55 - 0.25*0.5 = 0.425)
        std_greedy = select_chunks("q", results, embeddings, max_words=8, redundancy_weight=0.25)
        self.assertEqual([r.chunk.number for r in std_greedy.selected_chunks], [1, 2])

        # With coverage_weight=0.0, COVERAGE_AEOS matches standard greedy
        cov_zero = select_chunks_coverage(
            "q", results, embeddings, max_words=8, redundancy_weight=0.25, coverage_weight=0.0
        )
        self.assertEqual([r.chunk.number for r in cov_zero.selected_chunks], [1, 2])

        # With coverage_weight=0.40, DocB gets +0.40 bonus (0.55 + 0.40 - 0.125 = 0.825 > 0.55)
        cov = select_chunks_coverage(
            "q", results, embeddings, max_words=8, redundancy_weight=0.25, coverage_weight=0.40
        )
        self.assertEqual([r.chunk.number for r in cov.selected_chunks], [1, 3])
        self.assertEqual(cov.breakdown.distinct_sources, 2)
        self.assertLessEqual(cov.breakdown.total_words, 8)
        self.assertAlmostEqual(cov.breakdown.coverage_contribution, 0.80, places=5)

        # Verify evaluate_coverage_subset consistency
        cands = candidates_from_results(results, embeddings)
        subset_eval = evaluate_coverage_subset(
            [cands[0], cands[2]], redundancy_weight=0.25, coverage_weight=0.40
        )
        self.assertAlmostEqual(cov.breakdown.utility, subset_eval.utility, places=5)

    def test_zero_gold_label_leakage_in_objective_gap_eval(self) -> None:
        base_example = {
            "example_id": "q1",
            "question": "What connects DocA and DocB?",
            "reference_answer": "Bridge",
            "context_paragraphs": [
                {"title": "DocA", "text": "DocA founded in 1998. DocA moved later."},
                {"title": "DocB", "text": "DocB acquired DocA in 2005."},
            ],
            "supporting_facts": [
                {"title": "DocA", "sent_idx": 0, "text": "DocA founded in 1998."},
                {"title": "DocB", "sent_idx": 0, "text": "DocB acquired DocA in 2005."},
            ],
        }
        swapped_gold_example = dict(base_example)
        swapped_gold_example["supporting_facts"] = [
            {"title": "DocA", "sent_idx": 1, "text": "DocA moved later."}
        ]

        class _MockEmbedder:
            def __init__(self, _model_name: str) -> None:
                pass

            def encode(self, texts: list[str]) -> np.ndarray:
                out = []
                for t in texts:
                    if "DocA" in t and "DocB" in t:
                        out.append([1.0, 0.0, 0.0])
                    elif "DocA" in t:
                        out.append([0.8, 0.6, 0.0])
                    else:
                        out.append([0.7, 0.0, 0.71414])
                return np.array(out, dtype="float32")

        with tempfile.TemporaryDirectory() as tmp_dir:
            p1 = Path(tmp_dir) / "d1.json"
            p2 = Path(tmp_dir) / "d2.json"
            p1.write_text(json.dumps({"name": "D1", "examples": [base_example]}), encoding="utf-8")
            p2.write_text(
                json.dumps({"name": "D2", "examples": [swapped_gold_example]}), encoding="utf-8"
            )

            with (
                patch("experiments.evaluation.objective_gap_eval.Embedder", _MockEmbedder),
                patch("src.llm.generate_answer", side_effect=AssertionError("LLM must not be called")),
            ):
                r1 = run_objective_gap_evaluation(p1, top_k=2, max_words=240)
                r2 = run_objective_gap_evaluation(p2, top_k=2, max_words=240)

        for rec1, rec2 in zip(r1["runs"], r2["runs"]):
            self.assertEqual(rec1["mode"], rec2["mode"])
            if "selected_chunk_ids" in rec1:
                self.assertEqual(rec1["selected_chunk_ids"], rec2["selected_chunk_ids"])
            if "selected_sentences" in rec1:
                self.assertEqual(rec1["selected_sentences"], rec2["selected_sentences"])


if __name__ == "__main__":
    unittest.main()
