"""Tests for paired statistical analysis helpers."""

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.evaluation.statistical_analysis import (
    StatisticalAnalysisError,
    align_paired_records,
    analyze_pair,
    extract_paired_values,
    mcnemar_test,
    paired_bootstrap_ci,
    wilcoxon_signed_rank_test,
)


class StatisticalAnalysisTest(unittest.TestCase):
    def test_align_paired_records_and_filter_invalid_metrics(self) -> None:
        recs_a = [
            {"example_id": "q1", "evidence_f1": 0.8},
            {"example_id": "q2", "evidence_f1": None},
            {"example_id": "q3", "evidence_f1": 0.4},
            {"example_id": "only_a", "evidence_f1": 1.0},
        ]
        recs_b = [
            {"example_id": "q1", "evidence_f1": 0.5},
            {"example_id": "q2", "evidence_f1": 0.6},
            {"example_id": "q3", "evidence_f1": float("nan")},
            {"example_id": "only_b", "evidence_f1": 0.2},
        ]
        pairs, alignment = align_paired_records(recs_a, recs_b)
        self.assertEqual(alignment["n_paired"], 3)
        self.assertEqual(alignment["unmatched_a"], 1)
        self.assertEqual(alignment["unmatched_b"], 1)

        va, vb = extract_paired_values(pairs, "evidence_f1")
        self.assertEqual(list(va), [0.8])
        self.assertEqual(list(vb), [0.5])

    def test_paired_bootstrap_ci_deterministic_and_bounds(self) -> None:
        a = [0.8, 0.7, 0.9, 0.6, 0.85, 0.75, 0.95, 0.65]
        b = [0.4, 0.5, 0.6, 0.3, 0.55, 0.45, 0.50, 0.35]
        res1 = paired_bootstrap_ci(a, b, n_resamples=500, seed=42)
        res2 = paired_bootstrap_ci(a, b, n_resamples=500, seed=42)
        self.assertEqual(res1, res2)
        self.assertEqual(res1.n, 8)
        self.assertGreater(res1.mean_diff, 0.25)
        self.assertLessEqual(res1.ci_diff[0], res1.mean_diff)
        self.assertGreaterEqual(res1.ci_diff[1], res1.mean_diff)
        self.assertGreater(res1.cohens_dz, 0.0)

    def test_mcnemar_test_discordant_and_zero_discordant(self) -> None:
        a = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
        b = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        res = mcnemar_test(a, b)
        self.assertTrue(res.applicable)
        self.assertEqual(res.n, 10)
        self.assertEqual((res.n_10, res.n_01), (8, 1))
        self.assertEqual(res.discordant, 9)
        self.assertLess(res.p_value, 0.05)
        self.assertAlmostEqual(res.risk_difference, 0.7)
        self.assertGreater(res.odds_ratio_haldane, 1.0)

        same = [1, 0, 1, 0]
        res_same = mcnemar_test(same, same)
        self.assertFalse(res_same.applicable)
        self.assertEqual(res_same.reason, "no_discordant_pairs")
        self.assertEqual(res_same.p_value, 1.0)

    def test_wilcoxon_signed_rank_and_zero_diffs(self) -> None:
        a = [0.9, 0.8, 0.7, 0.85, 0.95, 0.75, 0.88]
        b = [0.4, 0.3, 0.2, 0.40, 0.50, 0.35, 0.41]
        res = wilcoxon_signed_rank_test(a, b)
        self.assertTrue(res.applicable)
        self.assertEqual(res.n, 7)
        self.assertEqual(res.n_nonzero, 7)
        self.assertLess(res.p_value, 0.05)
        self.assertAlmostEqual(res.rank_biserial_r, 1.0)
        self.assertGreater(res.cohens_dz, 0.0)

        res_zero = wilcoxon_signed_rank_test([0.5, 0.5], [0.5, 0.5])
        self.assertFalse(res_zero.applicable)
        self.assertEqual(res_zero.reason, "all_differences_zero")
        self.assertEqual(res_zero.p_value, 1.0)

    def test_analyze_pair_enriches_supporting_pair_recall_from_dataset(self) -> None:
        dataset_payload = {
            "name": "Mini",
            "examples": [
                {
                    "example_id": "q1",
                    "question": "Q1?",
                    "reference_answer": "Ans1",
                    "supporting_facts": [
                        {"title": "DocA", "sent_idx": 0, "text": "Fact A."},
                        {"title": "DocB", "sent_idx": 0, "text": "Fact B."},
                    ],
                    "context_paragraphs": [
                        {"title": "DocA", "text": "Fact A."},
                        {"title": "DocB", "text": "Fact B."},
                    ],
                },
                {
                    "example_id": "q2",
                    "question": "Q2?",
                    "reference_answer": "Ans2",
                    "supporting_facts": [
                        {"title": "DocC", "sent_idx": 0, "text": "Fact C."},
                        {"title": "DocD", "sent_idx": 0, "text": "Fact D."},
                    ],
                    "context_paragraphs": [
                        {"title": "DocC", "text": "Fact C."},
                        {"title": "DocD", "text": "Fact D."},
                    ],
                },
            ],
        }
        results_payload = {
            "runs": [
                {
                    "example_id": "q1",
                    "question": "Q1?",
                    "mode": "MODE_A",
                    "exact_match": 1.0,
                    "token_f1": 1.0,
                    "evidence_precision": 1.0,
                    "evidence_recall": 1.0,
                    "evidence_f1": 1.0,
                    "selected_chunk_ids": [1, 2],
                },
                {
                    "example_id": "q2",
                    "question": "Q2?",
                    "mode": "MODE_A",
                    "exact_match": 1.0,
                    "token_f1": 1.0,
                    "evidence_precision": 1.0,
                    "evidence_recall": 1.0,
                    "evidence_f1": 1.0,
                    "selected_chunk_ids": [1, 2],
                },
                {
                    "example_id": "q1",
                    "question": "Q1?",
                    "mode": "MODE_B",
                    "exact_match": 0.0,
                    "token_f1": 0.2,
                    "evidence_precision": 0.5,
                    "evidence_recall": 0.5,
                    "evidence_f1": 0.5,
                    "selected_chunk_ids": [1],
                },
                {
                    "example_id": "q2",
                    "question": "Q2?",
                    "mode": "MODE_B",
                    "exact_match": 0.0,
                    "token_f1": 0.3,
                    "evidence_precision": 0.5,
                    "evidence_recall": 0.5,
                    "evidence_f1": 0.5,
                    "selected_chunk_ids": [1],
                },
            ]
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            ds_path = Path(tmp_dir) / "ds.json"
            ds_path.write_text(json.dumps(dataset_payload), encoding="utf-8")
            report = analyze_pair(
                results_payload,
                "MODE_A",
                "MODE_B",
                dataset_path=ds_path,
                n_resamples=100,
                seed=42,
            )

        self.assertEqual(report["alignment"]["n_paired"], 2)
        spr_boot = report["bootstrap_ci_95"]["supporting_pair_recall"]
        self.assertEqual(spr_boot["mean_a"], 1.0)
        self.assertEqual(spr_boot["mean_b"], 0.0)
        para_boot = report["bootstrap_ci_95"]["supporting_paragraph_recall"]
        self.assertEqual(para_boot["mean_a"], 1.0)
        self.assertEqual(para_boot["mean_b"], 0.0)
        self.assertEqual(report["mcnemar"]["supporting_pair_recall"]["n_10"], 2)
        self.assertEqual(report["mcnemar"]["supporting_paragraph_recall"]["n_10"], 2)
        self.assertEqual(report["mcnemar"]["exact_match"]["n_10"], 2)

        with self.assertRaises(StatisticalAnalysisError):
            analyze_pair(results_payload, "MISSING", "MODE_B")


if __name__ == "__main__":
    unittest.main()
