"""Tests for the shared STANDARD_RAG and AERO_AEOS result contract."""

from dataclasses import fields
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import Chunk
from src.config import Settings
from src.rag_pipeline import RAGPipeline
from src.vector_store import SearchResult, VectorStore


class FakeEmbedder:
    """Returns deterministic embeddings without loading a model."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        if len(texts) == 1:
            return np.array([[1.0, 0.0]], dtype="float32")
        return np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")


class FakeStore:
    """Returns a fixed shared Top-K candidate list."""

    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[SearchResult]:
        return self.results[:top_k]


class PipelineModeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.results = [
            SearchResult(Chunk("alpha beta gamma delta", "test.txt", 1), 0.90),
            SearchResult(Chunk("zeta eta theta iota", "test.txt", 2), 0.80),
        ]
        self.pipeline = object.__new__(RAGPipeline)
        self.pipeline.settings = Settings(aeos_max_words=4, aeos_redundancy_weight=0.25)
        self.pipeline.embedder = FakeEmbedder()
        self.pipeline.store = FakeStore(self.results)

    def run_modes(self):
        with patch("src.rag_pipeline.generate_answer", return_value="test answer"):
            standard = self.pipeline.ask("test query", 2, "STANDARD_RAG")
            aeos = self.pipeline.ask("test query", 2, "AERO_AEOS")
        return standard, aeos

    def test_both_modes_share_identical_retrieval_candidates(self) -> None:
        standard, aeos = self.run_modes()
        self.assertEqual(standard.mode, "STANDARD_RAG")
        self.assertEqual(aeos.mode, "AERO_AEOS")
        self.assertEqual(standard.retrieved_chunks, aeos.retrieved_chunks)
        self.assertEqual(standard.retrieval_scores, aeos.retrieval_scores)

    def test_structured_result_fields_and_aeos_diagnostics(self) -> None:
        standard, aeos = self.run_modes()
        expected_fields = {
            "query", "retrieved_chunks", "selected_chunks", "retrieval_scores",
            "aeos_diagnostics", "input_word_count", "selected_word_count",
            "reduction_percentage", "answer", "mode",
        }
        self.assertEqual({field.name for field in fields(standard)}, expected_fields)
        self.assertIsNone(standard.aeos_diagnostics)
        self.assertEqual(len(aeos.aeos_diagnostics or []), 2)
        self.assertEqual(aeos.answer, "test answer")

    def test_word_reduction_calculation(self) -> None:
        standard, aeos = self.run_modes()
        self.assertEqual(standard.input_word_count, 8)
        self.assertEqual(standard.selected_word_count, 8)
        self.assertEqual(standard.reduction_percentage, 0.0)
        self.assertEqual(aeos.input_word_count, 8)
        self.assertEqual(aeos.selected_word_count, 4)
        self.assertEqual(aeos.reduction_percentage, 50.0)

    def test_aeos_reuses_vector_store_embeddings_without_reencoding(self) -> None:
        chunks = [item.chunk for item in self.results]
        embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
        self.pipeline.store = VectorStore(embeddings, chunks)
        self.pipeline.embedder = FakeEmbedder()

        with patch("src.rag_pipeline.generate_answer", return_value="test answer"):
            aeos = self.pipeline.ask("test query", 2, "AERO_AEOS")

        self.assertEqual(len(self.pipeline.embedder.calls), 1)
        self.assertEqual(self.pipeline.embedder.calls[0], ["test query"])
        self.assertEqual([item.chunk.number for item in aeos.selected_chunks], [1])

    def test_empty_retrieval_handled_safely_in_both_modes(self) -> None:
        self.pipeline.store = FakeStore([])
        self.pipeline.settings = Settings(llm_provider="extractive")

        standard = self.pipeline.ask("test query", 3, "STANDARD_RAG")
        aeos = self.pipeline.ask("test query", 3, "AERO_AEOS")

        for result in (standard, aeos):
            self.assertEqual(result.retrieved_chunks, [])
            self.assertEqual(result.selected_chunks, [])
            self.assertEqual(result.input_word_count, 0)
            self.assertEqual(result.selected_word_count, 0)
            self.assertEqual(result.reduction_percentage, 0.0)
            self.assertIn("No relevant context was retrieved.", result.answer)
        self.assertIsNone(standard.aeos_diagnostics)
        self.assertEqual(aeos.aeos_diagnostics, [])

    def test_all_four_modes_share_candidates_and_enforce_budget(self) -> None:
        chunks = [
            Chunk("one two three four five", "doc1.txt", 1),
            Chunk("dup two three four", "doc2.txt", 2),
            Chunk("alt two three four", "doc3.txt", 3),
        ]
        # Normalized query = [1, 0, 0] via FakeEmbedder (Wait: FakeEmbedder returns 2D [1,0] for len==1,
        # so use 2D normalized chunk vectors with scores 0.90, 0.85, 0.70).
        embeddings = np.array(
            [[0.90, 0.43589], [0.85, 0.52678], [0.70, -0.71414]],
            dtype="float32",
        )
        self.pipeline.store = VectorStore(embeddings, chunks)
        self.pipeline.embedder = FakeEmbedder()
        self.pipeline.settings = Settings(
            aeos_max_words=9,
            aeos_redundancy_weight=0.5,
            llm_provider="extractive",
        )

        retrieved = self.pipeline.retrieve("test query", 3)
        results = {
            mode: self.pipeline.ask_from_retrieved("test query", retrieved, mode)
            for mode in ("STANDARD_RAG", "BUDGET_MATCHED", "GREEDY_AEOS", "EXACT_AEOS")
        }

        for result in results.values():
            self.assertEqual(result.retrieved_chunks, retrieved)
        self.assertEqual(len(self.pipeline.embedder.calls), 1)

        self.assertEqual([c.chunk.number for c in results["STANDARD_RAG"].selected_chunks], [1, 2, 3])
        self.assertEqual(results["STANDARD_RAG"].selected_word_count, 13)

        self.assertEqual([c.chunk.number for c in results["BUDGET_MATCHED"].selected_chunks], [1, 2])
        self.assertEqual(results["BUDGET_MATCHED"].selected_word_count, 9)

        # Chunk 2 overlaps heavily with Chunk 1 (cos ~0.995 -> gain ~0.35 < 0.70), while Chunk 3 has cos <= 0.
        self.assertEqual([c.chunk.number for c in results["GREEDY_AEOS"].selected_chunks], [1, 3])
        self.assertEqual(results["GREEDY_AEOS"].selected_word_count, 9)
        self.assertEqual([c.chunk.number for c in results["EXACT_AEOS"].selected_chunks], [1, 3])
        self.assertEqual(results["EXACT_AEOS"].selected_word_count, 9)

    def test_main_cli_uses_default_data_dir_and_custom_data_dir(self) -> None:
        from src import main as cli_main

        captured_dirs: list[Path] = []
        fake_result = self.pipeline.ask_from_retrieved("test query", self.results, "AERO_AEOS")

        class _StubPipeline:
            def __init__(self, data_dir: Path, _settings: Settings) -> None:
                captured_dirs.append(data_dir)

            def ask(self, _question: str, _top_k: int, _mode: str | None = None):
                return fake_result

        custom_dir = Path("C:/custom/aero_docs")
        with (
            patch.object(cli_main, "RAGPipeline", _StubPipeline),
            patch.object(sys, "argv", ["main.py", "--question", "test query", "--mode", "AERO_AEOS"]),
        ):
            cli_main.main()

        with (
            patch.object(cli_main, "RAGPipeline", _StubPipeline),
            patch.object(
                sys,
                "argv",
                ["main.py", "--question", "test query", "--mode", "AERO_AEOS", "--data-dir", str(custom_dir)],
            ),
        ):
            cli_main.main()

        expected_default = Path(__file__).resolve().parent.parent / "data"
        self.assertEqual(captured_dirs, [expected_default, custom_dir])


if __name__ == "__main__":
    unittest.main()
