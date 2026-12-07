"""Tests for the selection-only lambda sensitivity analysis."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.evaluation.lambda_sensitivity import run_lambda_sensitivity


class _DeterministicEmbedder:
    def __init__(self, _model_name: str) -> None:
        self.encode_calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.encode_calls.append(list(texts))
        if len(texts) == 1:
            return np.array([[1.0, 0.0, 0.0]], dtype="float32")
        # 3 paragraphs -> 3 chunks matching Long (5w, 0.92), Compact1 (4w, 0.66), Compact2 (4w, 0.65)
        return np.array(
            [
                [0.92, 0.39192, 0.0],
                [0.66, 0.0, 0.75127],
                [0.65, -0.75993, 0.0],
            ],
            dtype="float32",
        )


class LambdaSensitivityTest(unittest.TestCase):
    def test_selection_only_reuses_pool_without_llm_and_records_diffs(self) -> None:
        dataset_payload = {
            "name": "Synthetic Sensitivity",
            "examples": [
                {
                    "example_id": "q1",
                    "question": "Which compact evidence?",
                    "reference_answer": "Compact evidence",
                    "supporting_facts": [
                        {"title": "DocB", "text": "Compact evidence one now."},
                        {"title": "DocC", "text": "Compact evidence two now."},
                    ],
                    "context_paragraphs": [
                        {"title": "DocA", "text": "Long top ranked evidence here."},
                        {"title": "DocB", "text": "Compact evidence one now."},
                        {"title": "DocC", "text": "Compact evidence two now."},
                    ],
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_path = Path(tmp_dir) / "sample.json"
            dataset_path.write_text(json.dumps(dataset_payload), encoding="utf-8")

            embedder_holder: list[_DeterministicEmbedder] = []

            def _make_embedder(model_name: str) -> _DeterministicEmbedder:
                inst = _DeterministicEmbedder(model_name)
                embedder_holder.append(inst)
                return inst

            with (
                patch("experiments.evaluation.lambda_sensitivity.Embedder", side_effect=_make_embedder),
                patch("src.llm.generate_answer", side_effect=AssertionError("LLM must not be called")),
            ):
                result = run_lambda_sensitivity(
                    dataset_path,
                    top_k=3,
                    max_words=8,
                    lambdas=(0.0, 0.25),
                )

        self.assertTrue(result["selection_only"])
        self.assertEqual(len(embedder_holder), 1)
        # 1 call for corpus chunks + 1 call for the query (shared across both lambdas).
        self.assertEqual(len(embedder_holder[0].encode_calls), 2)

        bm = result["budget_matched_runs"][0]
        self.assertEqual(bm["selected_chunk_ids"], [1])
        self.assertLessEqual(bm["selected_word_count"], 8)

        for key in ("0.0", "0.25"):
            run = result["lambda_runs"][key][0]
            self.assertEqual(run["retrieved_chunk_ids"], [1, 2, 3])
            self.assertEqual(run["GREEDY_AEOS"]["selected_chunk_ids"], [1])
            self.assertEqual(run["EXACT_AEOS"]["selected_chunk_ids"], [2, 3])
            self.assertTrue(run["selected_set_differs"])
            self.assertGreater(run["utility_gap"], 0.0)


if __name__ == "__main__":
    unittest.main()
