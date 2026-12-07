"""Tests for QA answer accuracy and sentence-level evidence evaluation metrics."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.evaluation.metrics import (
    chunk_contains_fact,
    chunk_contains_sentence,
    compute_evidence_metrics,
    compute_exact_match,
    compute_supporting_pair_recall,
    compute_supporting_paragraph_recall,
    compute_token_f1,
    normalize_answer,
    split_sentences,
    title_matches,
)


class MetricsTest(unittest.TestCase):
    def test_normalize_answer(self) -> None:
        self.assertEqual(normalize_answer("The Scott Derrickson!"), "scott derrickson")
        self.assertEqual(normalize_answer("  An   apple "), "apple")

    def test_exact_match(self) -> None:
        self.assertEqual(compute_exact_match("Scott Derrickson", "the scott derrickson"), 1.0)
        self.assertEqual(compute_exact_match("Ed Wood", "Scott Derrickson"), 0.0)

    def test_token_f1(self) -> None:
        self.assertAlmostEqual(compute_token_f1("Scott Derrickson director", "Scott Derrickson"), 0.80, places=2)
        self.assertEqual(compute_token_f1("completely different", "words here"), 0.0)

    def test_title_matches_and_chunk_contains_fact(self) -> None:
        self.assertTrue(title_matches("q01_Scott_Derrickson.txt", "Scott Derrickson"))
        self.assertFalse(title_matches("q01_Ed_Wood.txt", "Scott Derrickson"))

        # Title match + text match -> True
        self.assertTrue(
            chunk_contains_fact("q01_Scott_Derrickson.txt", "Scott Derrickson is a director.", "Scott Derrickson", "Scott Derrickson is a director.")
        )
        # Title mismatch + text match -> False (prevents cross-article false positives)
        self.assertFalse(
            chunk_contains_fact("q01_Ed_Wood.txt", "Scott Derrickson is a director.", "Scott Derrickson", "Scott Derrickson is a director.")
        )

    def test_evidence_metrics_calculation_and_deduplication(self) -> None:
        supporting_facts = [
            {"title": "Scott Derrickson", "text": "Scott Derrickson is an American film director."},
            {"title": "Ed Wood", "text": "Ed Wood was an American filmmaker and actor."},
        ]

        # Scenario 1: Perfect coverage (2 unique gold sentences)
        selected_perfect = [
            ("q01_Scott_Derrickson.txt", "Scott Derrickson is an American film director."),
            ("q01_Ed_Wood.txt", "Ed Wood was an American filmmaker and actor."),
        ]
        metrics_perfect = compute_evidence_metrics(selected_perfect, supporting_facts)
        self.assertEqual(metrics_perfect.recall, 1.0)
        self.assertEqual(metrics_perfect.precision, 1.0)
        self.assertEqual(metrics_perfect.f1, 1.0)

        # Scenario 2: Overlapping chunks containing duplicate sentences are deduplicated
        selected_overlapping = [
            ("q01_Scott_Derrickson.txt", "Scott Derrickson is an American film director."),
            ("q01_Scott_Derrickson.txt", "Scott Derrickson is an American film director."),  # Duplicate overlapping chunk
        ]
        metrics_overlap = compute_evidence_metrics(selected_overlapping, supporting_facts)
        self.assertEqual(metrics_overlap.recall, 0.5)
        self.assertEqual(metrics_overlap.precision, 1.0)  # Only 1 unique sentence selected, and it is gold!

        # Scenario 3: One gold chunk + one distractor chunk -> Recall 0.5, Precision 0.5
        selected_partial = [
            ("q01_Scott_Derrickson.txt", "Scott Derrickson is an American film director."),
            ("q01_Geography.txt", "Random irrelevant distractor text about geography."),
        ]
        metrics_partial = compute_evidence_metrics(selected_partial, supporting_facts)
        self.assertEqual(metrics_partial.recall, 0.5)
        self.assertEqual(metrics_partial.precision, 0.5)

        # Scenario 4: Title mismatch prevents false positive match
        selected_cross_article = [
            ("q01_Ed_Wood.txt", "Scott Derrickson is an American film director."),  # Right text, WRONG source title
        ]
        metrics_cross = compute_evidence_metrics(selected_cross_article, supporting_facts)
        self.assertEqual(metrics_cross.recall, 0.0)
        self.assertEqual(metrics_cross.precision, 0.0)

    def test_split_sentences_preserves_abbreviations_and_initials(self) -> None:
        ed_wood_sentence = (
            "Edward Davis Wood Jr. (October 10, 1924 \u2013 December 10, 1978) "
            "was an American filmmaker, actor, writer, producer, and director."
        )
        self.assertEqual(split_sentences(ed_wood_sentence), [ed_wood_sentence])

        ww2_sentence = (
            "Over 60 million people were killed, which was about 3% of the "
            "1940 world population (est. 2.3 billion)."
        )
        self.assertEqual(split_sentences(ww2_sentence), [ww2_sentence])

        mixed = (
            "Dr. Smith worked with C. Robert Cargill at St. Jude. "
            "The team played at the Androscoggin Bank Colis\u00e9e. "
            "They won the title."
        )
        self.assertEqual(
            split_sentences(mixed),
            [
                "Dr. Smith worked with C. Robert Cargill at St. Jude.",
                "The team played at the Androscoggin Bank Colis\u00e9e.",
                "They won the title.",
            ],
        )

    def test_title_matches_prevents_substring_false_positives(self) -> None:
        self.assertFalse(title_matches("Ed Wood", "Ed Wood (film)"))
        self.assertFalse(title_matches("Ed Wood (film)", "Ed Wood"))
        self.assertFalse(title_matches("q01_Ed_Wood.txt", "Ed Wood (film)"))
        self.assertFalse(title_matches("q01_Ed_Wood__film_.txt", "Ed Wood"))

        self.assertTrue(title_matches("Ed Wood", "Ed Wood"))
        self.assertTrue(title_matches("Ed Wood (film)", "Ed Wood (film)"))
        self.assertTrue(title_matches("q01_Ed_Wood.txt", "Ed Wood"))
        self.assertTrue(title_matches("q01_Ed_Wood__film_.txt", "Ed Wood (film)"))

    def test_hotpotqa_q01_ed_wood_evidence_regression(self) -> None:
        gold_ed_wood = (
            "Edward Davis Wood Jr. (October 10, 1924 \u2013 December 10, 1978) "
            "was an American filmmaker, actor, writer, producer, and director."
        )
        supporting_facts = [
            {
                "title": "Scott Derrickson",
                "text": "Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer.",
            },
            {"title": "Ed Wood", "text": gold_ed_wood},
        ]
        selected_chunks = [
            (
                "Ed Wood (film)",
                "Ed Wood is a 1994 American biographical period comedy-drama film directed and produced by Tim Burton.",
            ),
            ("Ed Wood", gold_ed_wood),
        ]
        metrics = compute_evidence_metrics(selected_chunks, supporting_facts)
        self.assertEqual(metrics.recall, 0.5)
        self.assertEqual(metrics.precision, 0.5)
        self.assertEqual(metrics.f1, 0.5)
        self.assertFalse(
            chunk_contains_fact("Ed Wood (film)", gold_ed_wood, "Ed Wood", gold_ed_wood)
        )

    def test_supporting_pair_recall_preserves_title_and_sent_idx(self) -> None:
        supporting_facts = [
            {
                "title": "DocA",
                "sent_idx": 0,
                "text": "DocA founded the original studio in 1998.",
            },
            {
                "title": "DocA",
                "sent_idx": 2,
                "text": "Its headquarters later moved to Boston, Massachusetts.",
            },
            {
                "title": "DocB",
                "sent_idx": 0,
                "text": "DocB acquired the studio catalog in 2005.",
            },
        ]

        # Missing sent_idx=2 within DocA -> 0.0
        partial = [
            ("DocA", "DocA founded the original studio in 1998."),
            ("DocB", "DocB acquired the studio catalog in 2005."),
        ]
        self.assertEqual(compute_supporting_pair_recall(partial, supporting_facts), 0.0)

        # Wrong article title despite identical text -> 0.0
        wrong_title = [
            ("DocA (film)", "DocA founded the original studio in 1998."),
            ("DocA", "Its headquarters later moved to Boston, Massachusetts."),
            ("DocB", "DocB acquired the studio catalog in 2005."),
        ]
        self.assertEqual(compute_supporting_pair_recall(wrong_title, supporting_facts), 0.0)

        # All (title, sent_idx) pairs matched -> 1.0
        complete = [
            (
                "DocA",
                "DocA founded the original studio in 1998. Its headquarters later moved to Boston, Massachusetts.",
            ),
            ("DocB", "DocB acquired the studio catalog in 2005."),
        ]
        self.assertEqual(compute_supporting_pair_recall(complete, supporting_facts), 1.0)

        # Raw [title, sent_idx] annotations resolved via context_paragraphs
        context_paragraphs = [
            {"title": "DocA", "text": "DocA zero. DocA one."},
            {"title": "DocB", "text": "DocB zero."},
        ]
        raw_sf = [["DocA", 1], ["DocB", 0]]
        self.assertEqual(
            compute_supporting_pair_recall(
                [("DocA", "DocA one."), ("DocB", "DocB zero.")],
                raw_sf,
                context_paragraphs=context_paragraphs,
            ),
            1.0,
        )
        self.assertEqual(
            compute_supporting_pair_recall(
                [("DocA", "DocA zero."), ("DocB", "DocB zero.")],
                raw_sf,
                context_paragraphs=context_paragraphs,
            ),
            0.0,
        )

    def test_supporting_paragraph_recall_edge_cases(self) -> None:
        # Multi-sentence paragraph (DocA has sent_idx 0 and 2) + DocB
        supporting_facts = [
            {
                "title": "DocA",
                "sent_idx": 0,
                "text": "DocA founded the original studio in 1998.",
            },
            {
                "title": "DocA",
                "sent_idx": 2,
                "text": "Its headquarters later moved to Boston, Massachusetts.",
            },
            {
                "title": "DocB",
                "sent_idx": 0,
                "text": "DocB acquired the studio catalog in 2005.",
            },
        ]

        # 1 matched sentence in DocA + DocB -> paragraph recall is 1.0 (while pair recall is 0.0)
        one_per_paragraph = [
            ("DocA", "DocA founded the original studio in 1998."),
            ("DocB", "DocB acquired the studio catalog in 2005."),
        ]
        self.assertEqual(compute_supporting_paragraph_recall(one_per_paragraph, supporting_facts), 1.0)
        self.assertEqual(compute_supporting_pair_recall(one_per_paragraph, supporting_facts), 0.0)

        # Missing gold paragraph (both DocA sentences matched, DocB missing) -> 0.0
        missing_doc_b = [
            (
                "DocA",
                "DocA founded the original studio in 1998. Its headquarters later moved to Boston, Massachusetts.",
            ),
        ]
        self.assertEqual(compute_supporting_paragraph_recall(missing_doc_b, supporting_facts), 0.0)

        # Duplicate titles collapsed to distinct gold title set
        duplicate_titles = [
            {"title": "DocA", "sent_idx": 0, "text": "DocA founded the original studio in 1998."},
            {"title": "DocA", "sent_idx": 0, "text": "DocA founded the original studio in 1998."},
        ]
        self.assertEqual(
            compute_supporting_paragraph_recall(
                [("DocA", "DocA founded the original studio in 1998.")],
                duplicate_titles,
            ),
            1.0,
        )

        # Empty annotations -> 1.0; empty selection with non-empty annotations -> 0.0
        self.assertEqual(compute_supporting_paragraph_recall([("DocA", "Text.")], []), 1.0)
        self.assertEqual(compute_supporting_paragraph_recall([], supporting_facts), 0.0)


if __name__ == "__main__":
    unittest.main()
