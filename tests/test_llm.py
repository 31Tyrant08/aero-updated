"""Tests for answer generation, QA prompt construction, and extractive fallback behavior."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import Chunk
from src.config import Settings
from src.llm import LLMConfigurationError, build_context, build_qa_messages, generate_answer
from src.vector_store import SearchResult


class LLMTest(unittest.TestCase):
    def setUp(self) -> None:
        self.chunk1 = Chunk("First selected chunk text.", "doc1.txt", 1)
        self.chunk2 = Chunk("Second selected chunk text.", "doc2.txt", 2)
        self.results = [
            SearchResult(self.chunk1, 0.90),
            SearchResult(self.chunk2, 0.80),
        ]

    def test_build_context_formats_all_chunks(self) -> None:
        context = build_context(self.results)
        self.assertIn("[Source: doc1.txt]\nFirst selected chunk text.", context)
        self.assertIn("[Source: doc2.txt]\nSecond selected chunk text.", context)

    def test_build_qa_messages_formatting(self) -> None:
        messages = build_qa_messages("Were Derrickson and Wood American?", "Derrickson was American. Wood was American.")
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Answer the question concisely using ONLY the provided context.", messages[0]["content"])
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Were Derrickson and Wood American?", messages[1]["content"])
        self.assertIn("Derrickson was American.", messages[1]["content"])

    def test_extractive_fallback_uses_all_selected_chunks(self) -> None:
        settings = Settings(llm_provider="extractive")
        answer = generate_answer("What is AERO?", self.results, settings)

        self.assertIn("First selected chunk text.", answer)
        self.assertIn("Second selected chunk text.", answer)
        self.assertIn("doc1.txt", answer)
        self.assertIn("doc2.txt", answer)

    def test_extractive_fallback_handles_empty_results(self) -> None:
        settings = Settings(llm_provider="extractive")
        answer = generate_answer("What is AERO?", [], settings)
        self.assertIn("No relevant context was retrieved.", answer)

    def test_unsupported_provider_raises_error(self) -> None:
        settings = Settings(llm_provider="invalid_provider")
        with self.assertRaises(LLMConfigurationError):
            generate_answer("What is AERO?", self.results, settings)

    def test_openai_missing_key_raises_error(self) -> None:
        settings = Settings(llm_provider="openai", openai_api_key=None)
        with self.assertRaises(LLMConfigurationError):
            generate_answer("What is AERO?", self.results, settings)


if __name__ == "__main__":
    unittest.main()
