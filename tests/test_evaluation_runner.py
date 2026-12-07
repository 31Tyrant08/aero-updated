"""Tests for local evaluation result serialization and aggregation."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.evaluation.run_evaluation import (
    MODES,
    aggregate_runs,
    build_payload,
    evaluate_example_modes,
)
from src.chunking import Chunk
from src.config import Settings
from src.evaluation_dataset import EvaluationExample
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore


class _SpyEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.array([[1.0, 0.0, 0.0]], dtype="float32")


class EvaluationRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            {
                "example_id": "q1",
                "question": "Question one",
                "mode": "STANDARD_RAG",
                "answer": "Answer one",
                "reference_answer": "Reference one",
                "exact_match": 0.0,
                "token_f1": 0.5,
                "evidence_precision": 0.5,
                "evidence_recall": 1.0,
                "evidence_f1": 0.67,
                "retrieved_chunk_ids": [1, 2],
                "selected_chunk_ids": [1, 2],
                "input_word_count": 10,
                "selected_word_count": 10,
                "reduction_percentage": 0.0,
                "latency_seconds": 0.10,
            },
            {
                "example_id": "q1",
                "question": "Question one",
                "mode": "AERO_AEOS",
                "answer": "Answer two",
                "reference_answer": "Reference one",
                "exact_match": 0.0,
                "token_f1": 0.5,
                "evidence_precision": 1.0,
                "evidence_recall": 1.0,
                "evidence_f1": 1.0,
                "retrieved_chunk_ids": [1, 2],
                "selected_chunk_ids": [1],
                "input_word_count": 10,
                "selected_word_count": 5,
                "reduction_percentage": 50.0,
                "latency_seconds": 0.20,
            },
        ]

    def test_result_format(self) -> None:
        payload = build_payload("Local set", 3, "extractive", "none", self.records)
        expected_fields = {
            "example_id", "question", "mode", "answer", "reference_answer",
            "exact_match", "token_f1", "evidence_precision", "evidence_recall", "evidence_f1",
            "retrieved_chunk_ids", "selected_chunk_ids", "input_word_count", "selected_word_count",
            "reduction_percentage", "latency_seconds",
        }
        self.assertEqual(set(payload["runs"][0]), expected_fields)
        self.assertEqual(payload["generation_provider"], "extractive")

    def test_basic_aggregation(self) -> None:
        statistics = aggregate_runs(self.records)
        self.assertEqual(statistics["STANDARD_RAG"]["average_input_words"], 10.0)
        self.assertEqual(statistics["STANDARD_RAG"]["average_reduction_percentage"], 0.0)
        self.assertEqual(statistics["STANDARD_RAG"]["average_evidence_precision"], 0.5)
        self.assertEqual(statistics["AERO_AEOS"]["average_evidence_precision"], 1.0)
        self.assertEqual(statistics["AERO_AEOS"]["average_selected_words"], 5.0)
        self.assertEqual(statistics["AERO_AEOS"]["average_reduction_percentage"], 50.0)
        self.assertEqual(statistics["AERO_AEOS"]["average_latency_seconds"], 0.20)

    def test_evaluate_example_modes_shares_candidate_pool_across_four_methods(self) -> None:
        # Chunk 1 (5w, score 0.92) blocks Chunks 2 & 3 (4w each, scores 0.66 & 0.65)
        # under max_words=8 for BUDGET_MATCHED and GREEDY_AEOS, while EXACT_AEOS picks [2, 3].
        chunks = [
            Chunk("Long top ranked evidence here.", "DocA", 1),
            Chunk("Compact evidence one now.", "DocB", 2),
            Chunk("Compact evidence two now.", "DocC", 3),
        ]
        embeddings = np.array(
            [
                [0.92, 0.39192, 0.0],
                [0.66, 0.0, 0.75127],
                [0.65, -0.75993, 0.0],
            ],
            dtype="float32",
        )
        embedder = _SpyEmbedder()
        pipeline = object.__new__(RAGPipeline)
        pipeline.settings = Settings(
            llm_provider="extractive",
            aeos_max_words=8,
            aeos_redundancy_weight=0.25,
        )
        pipeline.embedder = embedder
        pipeline.store = VectorStore(embeddings, chunks)

        example = EvaluationExample(
            question="Which evidence?",
            reference_answer="Compact evidence",
            example_id="ex1",
            supporting_facts=[
                {"title": "DocB", "text": "Compact evidence one now."},
                {"title": "DocC", "text": "Compact evidence two now."},
            ],
        )

        records = evaluate_example_modes(pipeline, example, top_k=3, modes=MODES)
        self.assertEqual([r["mode"] for r in records], list(MODES))
        # Retrieval happened only once across all four methods.
        self.assertEqual(len(embedder.calls), 1)
        shared_retrieved = records[0]["retrieved_chunk_ids"]
        self.assertEqual(shared_retrieved, [1, 2, 3])
        for record in records:
            self.assertEqual(record["retrieved_chunk_ids"], shared_retrieved)
            self.assertIn("selection_latency_seconds", record)
            self.assertGreaterEqual(record["selection_latency_seconds"], 0.0)
            self.assertIn("generation_latency_seconds", record)
            self.assertGreaterEqual(record["generation_latency_seconds"], 0.0)

        by_mode = {r["mode"]: r for r in records}
        self.assertEqual(by_mode["STANDARD_RAG"]["selected_chunk_ids"], [1, 2, 3])
        self.assertEqual(by_mode["STANDARD_RAG"]["selected_word_count"], 13)
        self.assertEqual(by_mode["STANDARD_RAG"]["supporting_pair_recall"], 1.0)
        self.assertEqual(by_mode["STANDARD_RAG"]["supporting_paragraph_recall"], 1.0)
        self.assertEqual(by_mode["BUDGET_MATCHED"]["selected_chunk_ids"], [1])
        self.assertEqual(by_mode["BUDGET_MATCHED"]["supporting_pair_recall"], 0.0)
        self.assertEqual(by_mode["BUDGET_MATCHED"]["supporting_paragraph_recall"], 0.0)
        self.assertEqual(by_mode["GREEDY_AEOS"]["selected_chunk_ids"], [1])
        self.assertEqual(by_mode["GREEDY_AEOS"]["supporting_pair_recall"], 0.0)
        self.assertEqual(by_mode["GREEDY_AEOS"]["supporting_paragraph_recall"], 0.0)
        self.assertEqual(by_mode["EXACT_AEOS"]["selected_chunk_ids"], [2, 3])
        self.assertEqual(by_mode["EXACT_AEOS"]["evidence_recall"], 1.0)
        self.assertEqual(by_mode["EXACT_AEOS"]["supporting_pair_recall"], 1.0)
        self.assertEqual(by_mode["EXACT_AEOS"]["supporting_paragraph_recall"], 1.0)
        for mode in ("BUDGET_MATCHED", "GREEDY_AEOS", "EXACT_AEOS"):
            self.assertLessEqual(by_mode[mode]["selected_word_count"], 8)

        payload = build_payload("Test", 3, "extractive", "none", records, modes=MODES)
        for mode in MODES:
            self.assertIn("average_selection_latency_seconds", payload["statistics"][mode])
            self.assertIn("average_generation_latency_seconds", payload["statistics"][mode])
            self.assertIn("average_supporting_pair_recall", payload["statistics"][mode])
            self.assertIn("average_supporting_paragraph_recall", payload["statistics"][mode])


if __name__ == "__main__":
    unittest.main()
