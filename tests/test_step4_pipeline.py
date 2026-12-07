"""Unit tests for Step 4 stratified sampling, Holm-Bonferroni correction, and 8-method selection eval."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.evaluation.convert_hotpotqa import create_stratified_sample
from experiments.evaluation.statistical_analysis import analyze_multiple_pairs, holm_bonferroni
from experiments.evaluation.step4_llm_eval import DEFAULT_TARGET_METHODS, run_step4_llm_eval
from experiments.evaluation.step4_selection_eval import ALL_EIGHT_METHODS, run_step4_selection_eval
from src.config import Settings
from src.llm import build_context


class Step4PipelineTest(unittest.TestCase):
    def test_stratified_sampler_reports_missing_levels_without_substitution(self) -> None:
        raw_items = []
        for i in range(16):
            raw_items.append(
                {
                    "_id": f"b_{i}",
                    "question": f"Bridge question {i}?",
                    "answer": "ans",
                    "type": "bridge",
                    "level": "hard",
                    "supporting_facts": [["TitleA", 0]],
                    "context": [["TitleA", ["Fact A."]], ["TitleB", ["Fact B."]]],
                }
            )
        for i in range(4):
            raw_items.append(
                {
                    "_id": f"c_{i}",
                    "question": f"Comparison question {i}?",
                    "answer": "yes",
                    "type": "comparison",
                    "level": "hard",
                    "supporting_facts": [["TitleA", 0]],
                    "context": [["TitleA", ["Fact A."]], ["TitleB", ["Fact B."]]],
                }
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "stratified.json"
            p1 = create_stratified_sample(
                num_examples=10, seed=42, output_path=out_path, raw_data=raw_items
            )
            p2 = create_stratified_sample(
                num_examples=10, seed=42, output_path=out_path, raw_data=raw_items
            )

        self.assertEqual([e["example_id"] for e in p1["examples"]], [e["example_id"] for e in p2["examples"]])
        self.assertEqual(p1["num_examples"], 10)
        self.assertEqual(p1["unavailable_levels"], ["easy", "medium"])
        self.assertEqual(p1["available_level_counts"], {"easy": 0, "medium": 0, "hard": 20})
        self.assertEqual(p1["sample_type_counts"], {"bridge": 8, "comparison": 2})
        self.assertIsNotNone(p1["warning"])

    def test_holm_bonferroni_and_multi_pair_analysis(self) -> None:
        adjusted = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
        self.assertAlmostEqual(adjusted[0], 0.04)
        self.assertAlmostEqual(adjusted[2], 0.09)
        self.assertAlmostEqual(adjusted[1], 0.09)
        self.assertAlmostEqual(adjusted[3], 0.20)

        payload = {
            "runs": [
                {"example_id": f"q{i}", "mode": "A", "evidence_f1": 0.9, "supporting_pair_recall": 1.0}
                for i in range(8)
            ]
            + [
                {"example_id": f"q{i}", "mode": "B", "evidence_f1": 0.5, "supporting_pair_recall": 0.0}
                for i in range(8)
            ]
            + [
                {"example_id": f"q{i}", "mode": "C", "evidence_f1": 0.5, "supporting_pair_recall": 0.0}
                for i in range(8)
            ]
        }
        multi = analyze_multiple_pairs(payload, [("A", "B"), ("A", "C")], n_resamples=50, seed=42)
        self.assertEqual(multi["correction_method"], "holm_bonferroni")
        self.assertEqual(multi["num_comparisons"], 2)
        for comp in multi["comparisons"]:
            self.assertIn("p_value_holm", comp["wilcoxon"]["evidence_f1"])
            self.assertIn("p_value_holm", comp["mcnemar"]["supporting_pair_recall"])
            self.assertGreaterEqual(
                comp["wilcoxon"]["evidence_f1"]["p_value_holm"],
                comp["wilcoxon"]["evidence_f1"]["p_value"],
            )

    def test_step4_eight_method_eval_groups_by_level_and_type(self) -> None:
        dataset_payload = {
            "name": "Mini Step4",
            "examples": [
                {
                    "example_id": "q1",
                    "question": "Bridge Q?",
                    "reference_answer": "Ans1",
                    "type": "bridge",
                    "level": "hard",
                    "supporting_facts": [
                        {"title": "DocA", "sent_idx": 0, "text": "DocA founded in 1998."},
                        {"title": "DocB", "sent_idx": 0, "text": "DocB acquired DocA."},
                    ],
                    "context_paragraphs": [
                        {"title": "DocA", "text": "DocA founded in 1998."},
                        {"title": "DocB", "text": "DocB acquired DocA."},
                    ],
                },
                {
                    "example_id": "q2",
                    "question": "Comparison Q?",
                    "reference_answer": "yes",
                    "type": "comparison",
                    "level": "hard",
                    "supporting_facts": [
                        {"title": "DocC", "sent_idx": 0, "text": "DocC is American."},
                    ],
                    "context_paragraphs": [
                        {"title": "DocC", "text": "DocC is American."},
                    ],
                },
            ],
        }

        class _MockEmbedder:
            def __init__(self, _model_name: str) -> None:
                pass

            def encode(self, texts: list[str]) -> np.ndarray:
                return np.tile(np.array([[1.0, 0.0]], dtype="float32"), (len(texts), 1))

        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_path = Path(tmp_dir) / "ds.json"
            ds_path.write_text(json.dumps(dataset_payload), encoding="utf-8")
            with (
                patch("experiments.evaluation.step4_selection_eval.Embedder", _MockEmbedder),
                patch("src.llm.generate_answer", side_effect=AssertionError("LLM must not be called")),
            ):
                report = run_step4_selection_eval(ds_path, top_k=5, max_words=240)

        self.assertEqual(set(report["statistics"].keys()), set(ALL_EIGHT_METHODS))
        self.assertIn("hard", report["statistics_by_level"])
        self.assertEqual(set(report["statistics_by_question_type"].keys()), {"bridge", "comparison"})

    def test_step4_llm_eval_checkpoint_resume_and_failure_logging(self) -> None:
        dataset_payload = {
            "name": "Mini Step4 LLM",
            "examples": [
                {
                    "example_id": "q1",
                    "question": "Bridge Q?",
                    "reference_answer": "Ans1",
                    "type": "bridge",
                    "level": "hard",
                    "supporting_facts": [{"title": "DocA", "sent_idx": 0, "text": "DocA founded in 1998."}],
                    "context_paragraphs": [
                        {"title": "DocA", "text": "DocA founded in 1998."},
                        {"title": "DocB", "text": "DocB acquired DocA."},
                    ],
                },
                {
                    "example_id": "q2",
                    "question": "Comparison Q?",
                    "reference_answer": "yes",
                    "type": "comparison",
                    "level": "hard",
                    "supporting_facts": [{"title": "DocC", "sent_idx": 0, "text": "DocC is American."}],
                    "context_paragraphs": [{"title": "DocC", "text": "DocC is American."}],
                },
            ],
        }

        class _MockEmbedder:
            def __init__(self, _model_name: str) -> None:
                pass

            def encode(self, texts: list[str]) -> np.ndarray:
                return np.tile(np.array([[1.0, 0.0]], dtype="float32"), (len(texts), 1))

        seen_calls: list[tuple[str, str]] = []

        def flaky_answer(question: str, results, _settings: Settings) -> str:
            ctx = build_context(results)
            self.assertIn("[Source:", ctx)
            seen_calls.append((question, ctx))
            if question == "Comparison Q?" and len(seen_calls) == 6:
                raise RuntimeError("transient error")
            return "Ans1" if question == "Bridge Q?" else "yes"

        settings = Settings(llm_provider="openai", llm_model="qwen-test")
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_path = Path(tmp_dir) / "ds.json"
            ckpt_path = Path(tmp_dir) / "ckpt.jsonl"
            ds_path.write_text(json.dumps(dataset_payload), encoding="utf-8")

            with patch("experiments.evaluation.step4_llm_eval.Embedder", _MockEmbedder):
                first = run_step4_llm_eval(
                    ds_path,
                    settings=settings,
                    methods=DEFAULT_TARGET_METHODS,
                    max_retries=0,
                    checkpoint_path=ckpt_path,
                    answer_fn=flaky_answer,
                )
                self.assertEqual(len(first["failures"]), 1)
                self.assertEqual(first["failures"][0]["example_id"], "q2")

                resumed_calls = 0

                def ok_answer(question: str, _results, _settings: Settings) -> str:
                    nonlocal resumed_calls
                    resumed_calls += 1
                    return "Ans1" if question == "Bridge Q?" else "yes"

                second = run_step4_llm_eval(
                    ds_path,
                    settings=settings,
                    methods=DEFAULT_TARGET_METHODS,
                    max_retries=0,
                    checkpoint_path=ckpt_path,
                    answer_fn=ok_answer,
                )

        # Only the 1 failed call from the first run should be retried on resume.
        self.assertEqual(resumed_calls, 1)
        self.assertEqual(len(second["failures"]), 0)
        self.assertEqual(set(second["statistics"].keys()), set(DEFAULT_TARGET_METHODS))
        self.assertAlmostEqual(second["statistics"]["BEAM_AEOS"]["average_exact_match"], 1.0)
        stats = analyze_multiple_pairs(
            second, [("SENTENCE_AEOS", "BUDGET_MATCHED")], n_resamples=20, seed=42
        )
        self.assertIn("exact_match", stats["comparisons"][0]["bootstrap_ci_95"])

    def test_step4_llm_eval_coverage_aeos_preserves_coverage_utility(self) -> None:
        dataset_payload = {
            "name": "Coverage Regression",
            "examples": [
                {
                    "example_id": "q_cov",
                    "question": "Bridge Q?",
                    "reference_answer": "Ans1",
                    "type": "bridge",
                    "level": "hard",
                    "supporting_facts": [{"title": "DocA", "sent_idx": 0, "text": "DocA founded in 1998."}],
                    "context_paragraphs": [
                        {"title": "DocA", "text": "DocA founded in 1998."},
                        {"title": "DocB", "text": "DocB acquired DocA."},
                    ],
                },
            ],
        }

        class _MockEmbedder:
            def __init__(self, _model_name: str) -> None:
                pass

            def encode(self, texts: list[str]) -> np.ndarray:
                return np.tile(np.array([[1.0, 0.0]], dtype="float32"), (len(texts), 1))

        settings = Settings(llm_provider="openai", llm_model="qwen-test")
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_path = Path(tmp_dir) / "ds.json"
            ds_path.write_text(json.dumps(dataset_payload), encoding="utf-8")
            with patch("experiments.evaluation.step4_llm_eval.Embedder", _MockEmbedder):
                report = run_step4_llm_eval(
                    ds_path,
                    settings=settings,
                    methods=ALL_EIGHT_METHODS,
                    top_k=5,
                    max_words=240,
                    redundancy_weight=0.25,
                    coverage_weight=0.25,
                    answer_fn=lambda _q, _r, _s: "Ans1",
                )

        self.assertEqual(len(report["failures"]), 0)
        self.assertEqual(set(report["statistics"].keys()), set(ALL_EIGHT_METHODS))
        cov_rec = next(r for r in report["runs"] if r["mode"] == "COVERAGE_AEOS")
        self.assertEqual(cov_rec["distinct_sources"], 2)
        self.assertEqual(cov_rec["coverage_weight"], 0.25)
        self.assertGreaterEqual(cov_rec["selection_latency_seconds"], 0.0)
        self.assertGreater(cov_rec["utility"], cov_rec["base_aeos_utility"])
        self.assertAlmostEqual(
            cov_rec["utility"],
            cov_rec["base_aeos_utility"] + 0.25 * cov_rec["distinct_sources"],
            places=9,
        )


if __name__ == "__main__":
    unittest.main()
