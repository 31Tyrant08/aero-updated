"""Run local AERO evaluation examples through both existing pipeline modes and compute QA + Evidence metrics."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluation.metrics import (
    compute_evidence_metrics,
    compute_exact_match,
    compute_supporting_pair_recall,
    compute_supporting_paragraph_recall,
    compute_token_f1,
)
from src.chunking import split_documents
from src.config import Settings
from src.embeddings import Embedder
from src.evaluation_dataset import EvaluationDatasetError, EvaluationExample, load_evaluation_dataset
from src.llm import generate_answer
from src.rag_pipeline import PipelineResult, RAGPipeline
from src.vector_store import VectorStore

DEFAULT_DATASET = PROJECT_ROOT / "experiments" / "evaluation" / "aero_sample_evaluation.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments" / "evaluation" / "results.json"
MODES = ("STANDARD_RAG", "BUDGET_MATCHED", "GREEDY_AEOS", "EXACT_AEOS")


def create_question_pipeline(
    example: EvaluationExample,
    settings: Settings,
    default_data_dir: Path,
    shared_embedder: Embedder | None = None,
) -> RAGPipeline:
    """Instantiate a RAGPipeline scoped strictly to the question's 10 context paragraphs when available."""
    if example.context_paragraphs:
        docs = [
            (item["title"], item["text"])
            for item in example.context_paragraphs
            if isinstance(item, dict) and "title" in item and "text" in item
        ]
        if docs:
            pipeline = object.__new__(RAGPipeline)
            pipeline.settings = settings
            pipeline.chunks = split_documents(docs)
            pipeline.embedder = shared_embedder or Embedder(settings.embedding_model)
            chunk_embeddings = pipeline.embedder.encode([c.text for c in pipeline.chunks])
            pipeline.store = VectorStore(chunk_embeddings, pipeline.chunks)
            return pipeline
    return RAGPipeline(default_data_dir, settings)


def evaluate_example_modes(
    pipeline: RAGPipeline,
    example: EvaluationExample,
    top_k: int,
    modes: tuple[str, ...] = MODES,
) -> list[dict]:
    """Evaluate all requested selection modes over the same retrieved candidate pool."""
    retrieved = pipeline.retrieve(example.question, top_k)
    input_words = sum(len(item.chunk.text.split()) for item in retrieved)
    records: list[dict] = []

    for mode in modes:
        sel_started = perf_counter()
        selected, diagnostics = pipeline.select(example.question, retrieved, mode)
        selection_latency = perf_counter() - sel_started

        gen_started = perf_counter()
        answer = generate_answer(example.question, selected, pipeline.settings)
        generation_latency = perf_counter() - gen_started
        total_latency = selection_latency + generation_latency

        selected_words = sum(len(item.chunk.text.split()) for item in selected)
        reduction = (
            ((input_words - selected_words) / input_words) * 100
            if input_words
            else 0.0
        )
        result = PipelineResult(
            query=example.question,
            retrieved_chunks=retrieved,
            selected_chunks=selected,
            retrieval_scores=[item.score for item in retrieved],
            aeos_diagnostics=diagnostics,
            input_word_count=input_words,
            selected_word_count=selected_words,
            reduction_percentage=reduction,
            answer=answer,
            mode=mode,
        )
        records.append(
            result_record(
                example,
                result,
                total_latency,
                selection_latency_seconds=selection_latency,
                generation_latency_seconds=generation_latency,
            )
        )
    return records


def result_record(
    example: EvaluationExample,
    result: PipelineResult,
    latency_seconds: float,
    selection_latency_seconds: float | None = None,
    generation_latency_seconds: float | None = None,
) -> dict:
    """Convert one structured pipeline result into a JSON-safe evaluation record with metrics."""
    em = compute_exact_match(result.answer, example.reference_answer)
    token_f1 = compute_token_f1(result.answer, example.reference_answer)

    supporting_facts = example.supporting_facts or []
    if not supporting_facts and example.relevant_source_information:
        supporting_facts = [{"title": "", "text": example.relevant_source_information}]

    selected_chunks = [(item.chunk.source, item.chunk.text) for item in result.selected_chunks]
    ev_metrics = compute_evidence_metrics(selected_chunks, supporting_facts)
    supporting_pair_recall = compute_supporting_pair_recall(
        selected_chunks, supporting_facts, example.context_paragraphs
    )
    supporting_paragraph_recall = compute_supporting_paragraph_recall(
        selected_chunks, supporting_facts, example.context_paragraphs
    )

    sel_latency = latency_seconds if selection_latency_seconds is None else selection_latency_seconds
    gen_latency = (
        max(0.0, latency_seconds - sel_latency)
        if generation_latency_seconds is None
        else generation_latency_seconds
    )

    return {
        "example_id": example.example_id,
        "question": example.question,
        "mode": result.mode,
        "answer": result.answer,
        "reference_answer": example.reference_answer,
        "exact_match": em,
        "token_f1": token_f1,
        "evidence_precision": ev_metrics.precision,
        "evidence_recall": ev_metrics.recall,
        "evidence_f1": ev_metrics.f1,
        "supporting_pair_recall": supporting_pair_recall,
        "supporting_paragraph_recall": supporting_paragraph_recall,
        "retrieved_chunk_ids": [item.chunk.number for item in result.retrieved_chunks],
        "selected_chunk_ids": [item.chunk.number for item in result.selected_chunks],
        "input_word_count": result.input_word_count,
        "selected_word_count": result.selected_word_count,
        "reduction_percentage": result.reduction_percentage,
        "selection_latency_seconds": sel_latency,
        "generation_latency_seconds": gen_latency,
        "latency_seconds": latency_seconds,
    }


def aggregate_runs(
    records: list[dict], modes: tuple[str, ...] | None = None
) -> dict[str, dict[str, float]]:
    """Calculate per-mode averages for all evaluation metrics."""
    mode_list = list(modes or MODES)
    for record in records:
        if record["mode"] not in mode_list:
            mode_list.append(record["mode"])

    statistics: dict[str, dict[str, float]] = {}
    for mode in mode_list:
        mode_records = [record for record in records if record["mode"] == mode]
        if not mode_records:
            statistics[mode] = {
                "average_exact_match": 0.0,
                "average_token_f1": 0.0,
                "average_evidence_precision": 0.0,
                "average_evidence_recall": 0.0,
                "average_evidence_f1": 0.0,
                "average_supporting_pair_recall": 0.0,
                "average_supporting_paragraph_recall": 0.0,
                "average_input_words": 0.0,
                "average_selected_words": 0.0,
                "average_reduction_percentage": 0.0,
                "average_selection_latency_seconds": 0.0,
                "average_generation_latency_seconds": 0.0,
                "average_latency_seconds": 0.0,
            }
            continue
        count = len(mode_records)
        statistics[mode] = {
            "average_exact_match": sum(r["exact_match"] for r in mode_records) / count,
            "average_token_f1": sum(r["token_f1"] for r in mode_records) / count,
            "average_evidence_precision": sum(r["evidence_precision"] for r in mode_records) / count,
            "average_evidence_recall": sum(r["evidence_recall"] for r in mode_records) / count,
            "average_evidence_f1": sum(r["evidence_f1"] for r in mode_records) / count,
            "average_supporting_pair_recall": sum(
                r.get(
                    "supporting_pair_recall",
                    1.0 if r.get("evidence_recall", 0.0) == 1.0 else 0.0,
                )
                for r in mode_records
            ) / count,
            "average_supporting_paragraph_recall": sum(
                r.get(
                    "supporting_paragraph_recall",
                    r.get(
                        "supporting_pair_recall",
                        1.0 if r.get("evidence_recall", 0.0) == 1.0 else 0.0,
                    ),
                )
                for r in mode_records
            ) / count,
            "average_input_words": sum(r["input_word_count"] for r in mode_records) / count,
            "average_selected_words": sum(r["selected_word_count"] for r in mode_records) / count,
            "average_reduction_percentage": sum(r["reduction_percentage"] for r in mode_records) / count,
            "average_selection_latency_seconds": sum(
                r.get("selection_latency_seconds", r["latency_seconds"]) for r in mode_records
            ) / count,
            "average_generation_latency_seconds": sum(
                r.get("generation_latency_seconds", 0.0) for r in mode_records
            ) / count,
            "average_latency_seconds": sum(r["latency_seconds"] for r in mode_records) / count,
        }
    return statistics


def build_payload(
    dataset_name: str,
    top_k: int,
    provider: str,
    model: str,
    records: list[dict],
    modes: tuple[str, ...] | None = None,
) -> dict:
    """Build the complete persisted evaluation report."""
    return {
        "dataset_name": dataset_name,
        "top_k": top_k,
        "generation_provider": provider,
        "llm_model": model if provider == "openai" else "none",
        "runs": records,
        "statistics": aggregate_runs(records, modes=modes),
    }


def main() -> None:
    """Run all selection modes for every local example and save the JSON report."""
    parser = argparse.ArgumentParser(
        description="Evaluate STANDARD_RAG, BUDGET_MATCHED, GREEDY_AEOS, and EXACT_AEOS."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-words", type=int, default=None)
    parser.add_argument("--redundancy-weight", type=float, default=None)
    parser.add_argument(
        "--llm-provider",
        choices=("extractive", "openai"),
        help="Defaults to AERO_LLM_PROVIDER environment variable or extractive.",
    )
    args = parser.parse_args()

    try:
        dataset = load_evaluation_dataset(args.dataset)
        base_settings = Settings()
        selected_provider = args.llm_provider if args.llm_provider is not None else base_settings.llm_provider
        settings = replace(
            base_settings,
            llm_provider=selected_provider,
            aeos_max_words=args.max_words if args.max_words is not None else base_settings.aeos_max_words,
            aeos_redundancy_weight=(
                args.redundancy_weight
                if args.redundancy_weight is not None
                else base_settings.aeos_redundancy_weight
            ),
        )
        default_data_dir = PROJECT_ROOT / "data"
        examples = dataset.examples[: args.limit] if args.limit is not None else dataset.examples

        # Pre-load embedder once to reuse across per-question pipelines
        shared_embedder = Embedder(settings.embedding_model)

        records: list[dict] = []
        for example in examples:
            pipeline = create_question_pipeline(example, settings, default_data_dir, shared_embedder)
            records.extend(evaluate_example_modes(pipeline, example, args.top_k, MODES))
    except (EvaluationDatasetError, ValueError, RuntimeError) as error:
        print(f"Error: {error}")
        return

    payload = build_payload(dataset.name, args.top_k, settings.llm_provider, settings.llm_model, records, modes=MODES)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as error:
        print(f"Error: Could not save results: {error}")
        return

    print(f"Completed {len(records)} runs for {len(examples)} questions.")
    print(f"Saved results to: {args.output}")
    for mode, values in payload["statistics"].items():
        print(
            f"{mode}: Exact Match={values['average_exact_match']:.3f}, "
            f"Token F1={values['average_token_f1']:.3f}, "
            f"Evidence Precision={values['average_evidence_precision']:.3f}, "
            f"Evidence Recall={values['average_evidence_recall']:.3f}, "
            f"Evidence F1={values['average_evidence_f1']:.3f}, "
            f"selected words={values['average_selected_words']:.1f}, "
            f"reduction={values['average_reduction_percentage']:.1f}%, "
            f"sel_latency={values['average_selection_latency_seconds']:.4f}s, "
            f"gen_latency={values['average_generation_latency_seconds']:.3f}s, "
            f"latency={values['average_latency_seconds']:.3f}s"
        )


if __name__ == "__main__":
    main()
