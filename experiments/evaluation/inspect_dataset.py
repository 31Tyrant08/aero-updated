"""Display the local AERO evaluation dataset without running any experiments."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation_dataset import EvaluationDatasetError, load_evaluation_dataset


DEFAULT_DATASET = PROJECT_ROOT / "experiments" / "evaluation" / "aero_sample_evaluation.json"


def main() -> None:
    """Load and print every local evaluation example."""
    parser = argparse.ArgumentParser(description="Inspect a local AERO evaluation dataset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()

    try:
        dataset = load_evaluation_dataset(args.dataset)
    except EvaluationDatasetError as error:
        print(f"Error: {error}")
        return

    print(f"Dataset: {dataset.name}")
    print(f"Number of questions: {len(dataset.examples)}")
    for number, example in enumerate(dataset.examples, start=1):
        print(f"\n[{number}] Question: {example.question}")
        print(f"Reference answer: {example.reference_answer}")
        print(
            "Referenced source information: "
            f"{example.relevant_source_information or 'Not available'}"
        )


if __name__ == "__main__":
    main()
