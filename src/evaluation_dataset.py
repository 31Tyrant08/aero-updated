"""Loading and validation for local AERO evaluation datasets."""

from dataclasses import dataclass
import json
from pathlib import Path


class EvaluationDatasetError(ValueError):
    """Raised when an evaluation dataset does not follow the expected format."""


@dataclass(frozen=True)
class EvaluationExample:
    """One question, reference answer, and optional source evidence."""

    question: str
    reference_answer: str
    relevant_source_information: str | None = None
    example_id: str | None = None
    supporting_facts: list[dict] | None = None
    context_paragraphs: list[dict] | None = None
    question_type: str | None = None
    level: str | None = None


@dataclass(frozen=True)
class EvaluationDataset:
    """A named collection of evaluation examples."""

    name: str
    examples: list[EvaluationExample]


def _required_text(item: dict, field_name: str, example_number: int) -> str:
    """Validate and return a required non-empty string field."""
    value = item.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise EvaluationDatasetError(
            f"Example {example_number} must contain a non-empty '{field_name}' string."
        )
    return value.strip()


def load_evaluation_dataset(path: Path) -> EvaluationDataset:
    """Load a JSON evaluation dataset and validate its examples."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise EvaluationDatasetError(f"Could not read dataset: {path}") from error
    except json.JSONDecodeError as error:
        raise EvaluationDatasetError(f"Dataset is not valid JSON: {error}") from error

    if not isinstance(raw, dict):
        raise EvaluationDatasetError("Dataset root must be a JSON object.")
    name = raw.get("name", path.stem)
    if not isinstance(name, str) or not name.strip():
        raise EvaluationDatasetError("Dataset 'name' must be a non-empty string.")
    records = raw.get("examples")
    if not isinstance(records, list) or not records:
        raise EvaluationDatasetError("Dataset must contain a non-empty 'examples' list.")

    examples: list[EvaluationExample] = []
    for number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise EvaluationDatasetError(f"Example {number} must be a JSON object.")
        source = record.get("relevant_source_information")
        if source is not None and (not isinstance(source, str) or not source.strip()):
            raise EvaluationDatasetError(
                f"Example {number} has invalid 'relevant_source_information'."
            )
        examples.append(
            EvaluationExample(
                question=_required_text(record, "question", number),
                reference_answer=_required_text(record, "reference_answer", number),
                relevant_source_information=source.strip() if source else None,
                example_id=record.get("example_id"),
                supporting_facts=record.get("supporting_facts"),
                context_paragraphs=record.get("context_paragraphs"),
                question_type=record.get("type"),
                level=record.get("level"),
            )
        )
    return EvaluationDataset(name.strip(), examples)
