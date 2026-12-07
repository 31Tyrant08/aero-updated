"""Regression tests for the controlled AEOS synthetic benchmark."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.aeos_synthetic_benchmark import build_cases, run_case


class SyntheticBenchmarkTest(unittest.TestCase):
    def test_controlled_cases_include_greedy_exact_difference(self) -> None:
        outcomes = []
        for case in build_cases():
            greedy_candidates, _, exact = run_case(case)
            greedy_ids = {candidate.result.chunk.number for candidate in greedy_candidates}
            exact_ids = {candidate.result.chunk.number for candidate in exact.selected_candidates}
            outcomes.append(greedy_ids == exact_ids)

        self.assertIn(False, outcomes)
        self.assertIn(True, outcomes)


if __name__ == "__main__":
    unittest.main()
