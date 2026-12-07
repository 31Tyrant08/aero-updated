"""Selection-only lambda sensitivity analysis comparing GREEDY_AEOS, EXACT_AEOS, and BUDGET_MATCHED."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluation.metrics import compute_evidence_metrics
from experiments.evaluation.run_evaluation import create_question_pipeline
from src.aeos import budget_matched_selection, select_chunks
from src.config import Settings
from src.embeddings import Embedder
from src.evaluation_dataset import EvaluationExample, load_evaluation_dataset
from src.exact_optimizer import candidates_from_results, evaluate_subset, optimize_exact

DEFAULT_DATASET = PROJECT_ROOT / "experiments" / "evaluation" / "hotpotqa_sample_50.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments" / "evaluation" / "lambda_sensitivity_50.json"
DEFAULT_LAMBDAS = (0.0, 0.1, 0.25, 0.5)


def _supporting_facts_for(example: EvaluationExample) -> list[dict]:
    if example.supporting_facts:
        return example.supporting_facts
    if example.relevant_source_information:
        return [{"title": "", "text": example.relevant_source_information}]
    return []


def _selection_metrics(
    selected_chunks,
    input_words: int,
    supporting_facts: list[dict],
    selection_latency: float,
    utility: float | None = None,
) -> dict:
    selected_pairs = [(item.chunk.source, item.chunk.text) for item in selected_chunks]
    ev = compute_evidence_metrics(selected_pairs, supporting_facts)
    selected_words = sum(len(item.chunk.text.split()) for item in selected_chunks)
    reduction = ((input_words - selected_words) / input_words) * 100 if input_words else 0.0
    record = {
        "selected_chunk_ids": [item.chunk.number for item in selected_chunks],
        "selected_word_count": selected_words,
        "reduction_percentage": reduction,
        "evidence_precision": ev.precision,
        "evidence_recall": ev.recall,
        "evidence_f1": ev.f1,
        "selection_latency_seconds": selection_latency,
    }
    if utility is not None:
        record["utility"] = utility
    return record


def _aggregate_method(records: list[dict], include_utility: bool = False) -> dict[str, float]:
    count = len(records)
    if count == 0:
        return {}
    agg = {
        "average_evidence_precision": sum(r["evidence_precision"] for r in records) / count,
        "average_evidence_recall": sum(r["evidence_recall"] for r in records) / count,
        "average_evidence_f1": sum(r["evidence_f1"] for r in records) / count,
        "average_selected_words": sum(r["selected_word_count"] for r in records) / count,
        "average_reduction_percentage": sum(r["reduction_percentage"] for r in records) / count,
        "average_selection_latency_seconds": sum(r["selection_latency_seconds"] for r in records) / count,
    }
    if include_utility:
        agg["average_utility"] = sum(r["utility"] for r in records) / count
    return agg


def run_lambda_sensitivity(
    dataset_path: Path,
    top_k: int = 5,
    max_words: int = 240,
    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS,
    limit: int | None = None,
) -> dict:
    """Run selection-only evaluation across lambda values on a shared candidate pool."""
    dataset = load_evaluation_dataset(dataset_path)
    examples = dataset.examples[:limit] if limit is not None else dataset.examples
    settings = Settings(aeos_max_words=max_words)
    shared_embedder = Embedder(settings.embedding_model)
    default_data_dir = PROJECT_ROOT / "data"

    budget_matched_runs: list[dict] = []
    lambda_runs: dict[str, list[dict]] = {str(lam): [] for lam in lambdas}

    for example in examples:
        pipeline = create_question_pipeline(example, settings, default_data_dir, shared_embedder)
        retrieved = pipeline.retrieve(example.question, top_k)
        input_words = sum(len(item.chunk.text.split()) for item in retrieved)
        retrieved_ids = [item.chunk.number for item in retrieved]
        supporting_facts = _supporting_facts_for(example)

        bm_start = perf_counter()
        bm_selection = budget_matched_selection(retrieved, max_words)
        bm_latency = perf_counter() - bm_start
        bm_metrics = _selection_metrics(
            bm_selection.selected_chunks, input_words, supporting_facts, bm_latency
        )
        budget_matched_runs.append(
            {
                "example_id": example.example_id,
                "question": example.question,
                "retrieved_chunk_ids": retrieved_ids,
                "input_word_count": input_words,
                **bm_metrics,
            }
        )

        if retrieved:
            candidate_embeddings = pipeline._candidate_embeddings(retrieved)
            candidates = candidates_from_results(retrieved, candidate_embeddings)
        else:
            candidate_embeddings = None
            candidates = []

        for lam in lambdas:
            if retrieved and candidate_embeddings is not None:
                g_start = perf_counter()
                greedy_sel = select_chunks(
                    example.question, retrieved, candidate_embeddings, max_words, lam
                )
                g_latency = perf_counter() - g_start
                greedy_selected = greedy_sel.selected_chunks
                greedy_selected_set = set(greedy_selected)
                greedy_candidates = [c for c in candidates if c.result in greedy_selected_set]
                g_utility = evaluate_subset(greedy_candidates, lam).utility

                e_start = perf_counter()
                exact_sel = optimize_exact(candidates, max_words, lam)
                e_latency = perf_counter() - e_start
                exact_selected = [c.result for c in exact_sel.selected_candidates]
                e_utility = exact_sel.breakdown.utility
            else:
                g_latency = 0.0
                e_latency = 0.0
                greedy_selected = []
                exact_selected = []
                g_utility = 0.0
                e_utility = 0.0

            greedy_metrics = _selection_metrics(
                greedy_selected, input_words, supporting_facts, g_latency, utility=g_utility
            )
            exact_metrics = _selection_metrics(
                exact_selected, input_words, supporting_facts, e_latency, utility=e_utility
            )
            set_differs = (
                set(greedy_metrics["selected_chunk_ids"])
                != set(exact_metrics["selected_chunk_ids"])
            )

            lambda_runs[str(lam)].append(
                {
                    "example_id": example.example_id,
                    "question": example.question,
                    "lambda": lam,
                    "retrieved_chunk_ids": retrieved_ids,
                    "input_word_count": input_words,
                    "GREEDY_AEOS": greedy_metrics,
                    "EXACT_AEOS": exact_metrics,
                    "selected_set_differs": set_differs,
                    "utility_gap": e_utility - g_utility,
                }
            )

    by_lambda_stats: dict[str, dict] = {}
    for lam in lambdas:
        key = str(lam)
        runs = lambda_runs[key]
        greedy_recs = [r["GREEDY_AEOS"] for r in runs]
        exact_recs = [r["EXACT_AEOS"] for r in runs]
        diff_ids = [r["example_id"] for r in runs if r["selected_set_differs"]]
        count = len(runs)
        by_lambda_stats[key] = {
            "lambda": lam,
            "GREEDY_AEOS": _aggregate_method(greedy_recs, include_utility=True),
            "EXACT_AEOS": _aggregate_method(exact_recs, include_utility=True),
            "selected_set_diff_count": len(diff_ids),
            "selected_set_diff_rate": (len(diff_ids) / count) if count else 0.0,
            "average_utility_gap": (
                sum(r["utility_gap"] for r in runs) / count if count else 0.0
            ),
            "diff_example_ids": diff_ids,
        }

    return {
        "dataset_name": dataset.name,
        "num_questions": len(examples),
        "top_k": top_k,
        "max_words": max_words,
        "lambdas": list(lambdas),
        "selection_only": True,
        "statistics": {
            "BUDGET_MATCHED": _aggregate_method(budget_matched_runs, include_utility=False),
            "by_lambda": by_lambda_stats,
        },
        "budget_matched_runs": budget_matched_runs,
        "lambda_runs": lambda_runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run selection-only lambda sensitivity analysis.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-words", type=int, default=240)
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(DEFAULT_LAMBDAS))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    payload = run_lambda_sensitivity(
        args.dataset,
        top_k=args.top_k,
        max_words=args.max_words,
        lambdas=tuple(args.lambdas),
        limit=args.limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    bm = payload["statistics"]["BUDGET_MATCHED"]
    print(f"Saved lambda sensitivity results ({payload['num_questions']} questions) to: {args.output}")
    print(
        f"BUDGET_MATCHED: EvP={bm['average_evidence_precision']:.3f}, "
        f"EvR={bm['average_evidence_recall']:.3f}, EvF1={bm['average_evidence_f1']:.3f}, "
        f"words={bm['average_selected_words']:.1f}, red={bm['average_reduction_percentage']:.1f}%, "
        f"sel_t={bm['average_selection_latency_seconds']:.5f}s"
    )
    for key, stats in payload["statistics"]["by_lambda"].items():
        g = stats["GREEDY_AEOS"]
        e = stats["EXACT_AEOS"]
        print(
            f"\nlambda={key} | set_diffs={stats['selected_set_diff_count']}/{payload['num_questions']} "
            f"| avg_utility_gap={stats['average_utility_gap']:.5f}"
        )
        print(
            f"  GREEDY_AEOS: EvP={g['average_evidence_precision']:.3f}, EvR={g['average_evidence_recall']:.3f}, "
            f"EvF1={g['average_evidence_f1']:.3f}, words={g['average_selected_words']:.1f}, "
            f"red={g['average_reduction_percentage']:.1f}%, util={g['average_utility']:.4f}, "
            f"sel_t={g['average_selection_latency_seconds']:.5f}s"
        )
        print(
            f"  EXACT_AEOS : EvP={e['average_evidence_precision']:.3f}, EvR={e['average_evidence_recall']:.3f}, "
            f"EvF1={e['average_evidence_f1']:.3f}, words={e['average_selected_words']:.1f}, "
            f"red={e['average_reduction_percentage']:.1f}%, util={e['average_utility']:.4f}, "
            f"sel_t={e['average_selection_latency_seconds']:.5f}s"
        )


if __name__ == "__main__":
    main()
