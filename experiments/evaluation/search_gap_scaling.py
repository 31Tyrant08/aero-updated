"""Selection-only search-gap scaling comparison across GREEDY, BEAM, SWAP, and EXACT AEOS."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluation.metrics import (
    compute_evidence_metrics,
    compute_supporting_pair_recall,
    compute_supporting_paragraph_recall,
)
from experiments.evaluation.run_evaluation import create_question_pipeline
from src.aeos import select_chunks
from src.config import Settings
from src.embeddings import Embedder
from src.evaluation_dataset import EvaluationExample, load_evaluation_dataset
from src.exact_optimizer import candidates_from_results, evaluate_subset, optimize_exact
from src.search_optimizers import beam_search_aeos, swap_search_aeos

DEFAULT_DATASET = PROJECT_ROOT / "experiments" / "evaluation" / "hotpotqa_sample_50.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments" / "evaluation" / "search_gap_scaling_50.json"
DEFAULT_K_VALUES = (5, 8, 10)
METHODS = ("GREEDY_AEOS", "BEAM_AEOS", "SWAP_AEOS", "EXACT_AEOS")


def _supporting_facts_for(example: EvaluationExample) -> list[dict]:
    if example.supporting_facts:
        return example.supporting_facts
    if example.relevant_source_information:
        return [{"title": "", "text": example.relevant_source_information}]
    return []


def _record_selection(
    selected_results,
    utility: float,
    input_words: int,
    supporting_facts: list[dict],
    context_paragraphs: list[dict] | None,
    selection_latency: float,
    diagnostics: dict | None = None,
) -> dict:
    selected_pairs = [(item.chunk.source, item.chunk.text) for item in selected_results]
    ev = compute_evidence_metrics(selected_pairs, supporting_facts)
    spr = compute_supporting_pair_recall(selected_pairs, supporting_facts, context_paragraphs)
    spara = compute_supporting_paragraph_recall(
        selected_pairs, supporting_facts, context_paragraphs
    )
    selected_words = sum(len(item.chunk.text.split()) for item in selected_results)
    reduction = ((input_words - selected_words) / input_words) * 100 if input_words else 0.0
    record = {
        "selected_chunk_ids": [item.chunk.number for item in selected_results],
        "selected_word_count": selected_words,
        "reduction_percentage": reduction,
        "utility": utility,
        "evidence_precision": ev.precision,
        "evidence_recall": ev.recall,
        "evidence_f1": ev.f1,
        "supporting_pair_recall": spr,
        "supporting_paragraph_recall": spara,
        "selection_latency_seconds": selection_latency,
    }
    if diagnostics is not None:
        record["search_diagnostics"] = diagnostics
    return record


def _aggregate_for_k(runs: list[dict]) -> dict:
    count = len(runs)
    if count == 0:
        return {}
    by_method: dict[str, dict] = {}
    for method in METHODS:
        recs = [r[method] for r in runs]
        exact_recs = [r["EXACT_AEOS"] for r in runs]
        gaps = [e["utility"] - m["utility"] for m, e in zip(recs, exact_recs)]
        exact_matches = sum(
            1
            for m, e in zip(recs, exact_recs)
            if set(m["selected_chunk_ids"]) == set(e["selected_chunk_ids"])
        )
        util_matches = sum(1 for g in gaps if abs(g) <= 1e-9)
        by_method[method] = {
            "average_utility": sum(m["utility"] for m in recs) / count,
            "average_utility_gap_vs_exact": sum(gaps) / count,
            "max_utility_gap_vs_exact": max(gaps),
            "exact_set_match_rate": exact_matches / count,
            "exact_utility_match_rate": util_matches / count,
            "average_evidence_precision": sum(m["evidence_precision"] for m in recs) / count,
            "average_evidence_recall": sum(m["evidence_recall"] for m in recs) / count,
            "average_evidence_f1": sum(m["evidence_f1"] for m in recs) / count,
            "average_supporting_pair_recall": sum(m["supporting_pair_recall"] for m in recs) / count,
            "average_supporting_paragraph_recall": sum(
                m["supporting_paragraph_recall"] for m in recs
            ) / count,
            "average_selected_words": sum(m["selected_word_count"] for m in recs) / count,
            "average_reduction_percentage": sum(m["reduction_percentage"] for m in recs) / count,
            "average_selection_latency_seconds": sum(
                m["selection_latency_seconds"] for m in recs
            ) / count,
        }
        if method == "SWAP_AEOS":
            by_method[method]["average_swaps_performed"] = (
                sum(m["search_diagnostics"]["swaps_performed"] for m in recs) / count
            )
            by_method[method]["questions_improved_over_greedy"] = sum(
                1 for m in recs if m["search_diagnostics"]["swaps_performed"] > 0
            )
        elif method == "BEAM_AEOS":
            by_method[method]["average_states_evaluated"] = (
                sum(m["search_diagnostics"]["states_evaluated"] for m in recs) / count
            )
    return by_method


def run_search_gap_scaling(
    dataset_path: Path,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    max_words: int = 240,
    redundancy_weight: float = 0.25,
    beam_width: int = 4,
    limit: int | None = None,
) -> dict:
    """Compare GREEDY, BEAM, SWAP, and EXACT on identical Top-K pools without LLM calls."""
    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("k_values must contain positive integers.")
    dataset = load_evaluation_dataset(dataset_path)
    examples = dataset.examples[:limit] if limit is not None else dataset.examples
    settings = Settings(aeos_max_words=max_words, aeos_redundancy_weight=redundancy_weight)
    shared_embedder = Embedder(settings.embedding_model)
    default_data_dir = PROJECT_ROOT / "data"

    max_k = max(k_values)
    runs_by_k: dict[str, list[dict]] = {str(k): [] for k in k_values}

    for example in examples:
        pipeline = create_question_pipeline(example, settings, default_data_dir, shared_embedder)
        retrieved_max = pipeline.retrieve(example.question, max_k)
        supporting_facts = _supporting_facts_for(example)

        for k in k_values:
            retrieved_k = retrieved_max[:k]
            input_words = sum(len(item.chunk.text.split()) for item in retrieved_k)
            retrieved_ids = [item.chunk.number for item in retrieved_k]

            if retrieved_k:
                candidate_embeddings = pipeline._candidate_embeddings(retrieved_k)
                candidates = candidates_from_results(retrieved_k, candidate_embeddings)

                g_start = perf_counter()
                greedy_sel = select_chunks(
                    example.question, retrieved_k, candidate_embeddings, max_words, redundancy_weight
                )
                g_latency = perf_counter() - g_start
                g_set = set(greedy_sel.selected_chunks)
                g_cands = [c for c in candidates if c.result in g_set]
                g_util = evaluate_subset(g_cands, redundancy_weight).utility
                g_selected = greedy_sel.selected_chunks

                b_start = perf_counter()
                beam_res = beam_search_aeos(
                    candidates, max_words, redundancy_weight, beam_width=beam_width
                )
                b_latency = perf_counter() - b_start
                b_selected = [c.result for c in beam_res.selected_candidates]
                b_util = beam_res.breakdown.utility
                b_diag = beam_res.diagnostics

                s_start = perf_counter()
                swap_res = swap_search_aeos(candidates, max_words, redundancy_weight)
                s_latency = perf_counter() - s_start
                s_selected = [c.result for c in swap_res.selected_candidates]
                s_util = swap_res.breakdown.utility
                s_diag = swap_res.diagnostics

                e_start = perf_counter()
                exact_res = optimize_exact(candidates, max_words, redundancy_weight)
                e_latency = perf_counter() - e_start
                e_selected = [c.result for c in exact_res.selected_candidates]
                e_util = exact_res.breakdown.utility
            else:
                g_latency = b_latency = s_latency = e_latency = 0.0
                g_selected = b_selected = s_selected = e_selected = []
                g_util = b_util = s_util = e_util = 0.0
                b_diag = {"method": "BEAM_AEOS", "beam_width": beam_width, "states_evaluated": 1, "depth_reached": 0}
                s_diag = {"method": "SWAP_AEOS", "initial_utility": 0.0, "swaps_performed": 0, "candidates_evaluated": 0, "converged": True}

            g_rec = _record_selection(
                g_selected, g_util, input_words, supporting_facts, example.context_paragraphs, g_latency
            )
            b_rec = _record_selection(
                b_selected, b_util, input_words, supporting_facts, example.context_paragraphs, b_latency, b_diag
            )
            s_rec = _record_selection(
                s_selected, s_util, input_words, supporting_facts, example.context_paragraphs, s_latency, s_diag
            )
            e_rec = _record_selection(
                e_selected, e_util, input_words, supporting_facts, example.context_paragraphs, e_latency
            )

            runs_by_k[str(k)].append(
                {
                    "example_id": example.example_id,
                    "question": example.question,
                    "top_k_requested": k,
                    "candidate_count": len(retrieved_k),
                    "retrieved_chunk_ids": retrieved_ids,
                    "input_word_count": input_words,
                    "GREEDY_AEOS": g_rec,
                    "BEAM_AEOS": b_rec,
                    "SWAP_AEOS": s_rec,
                    "EXACT_AEOS": e_rec,
                    "utility_gaps": {
                        "GREEDY_AEOS": e_util - g_util,
                        "BEAM_AEOS": e_util - b_util,
                        "SWAP_AEOS": e_util - s_util,
                        "EXACT_AEOS": 0.0,
                    },
                }
            )

    stats_by_k = {str(k): _aggregate_for_k(runs_by_k[str(k)]) for k in k_values}
    return {
        "dataset_name": dataset.name,
        "num_questions": len(examples),
        "k_values": list(k_values),
        "max_words": max_words,
        "redundancy_weight": redundancy_weight,
        "beam_width": beam_width,
        "selection_only": True,
        "statistics_by_k": stats_by_k,
        "runs_by_k": runs_by_k,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run selection-only search-gap scaling analysis.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--k-values", type=int, nargs="+", default=list(DEFAULT_K_VALUES))
    parser.add_argument("--max-words", type=int, default=240)
    parser.add_argument("--redundancy-weight", type=float, default=0.25)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    payload = run_search_gap_scaling(
        args.dataset,
        k_values=tuple(args.k_values),
        max_words=args.max_words,
        redundancy_weight=args.redundancy_weight,
        beam_width=args.beam_width,
        limit=args.limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Saved search-gap scaling results ({payload['num_questions']} questions, "
        f"B={payload['max_words']}, lambda={payload['redundancy_weight']}, "
        f"beam_width={payload['beam_width']}) to: {args.output}"
    )
    for k_str, stats in payload["statistics_by_k"].items():
        print(f"\n=== Top-K = {k_str} ===")
        for method in METHODS:
            s = stats[method]
            print(
                f"  {method:11s}: util={s['average_utility']:.5f} "
                f"(gap={s['average_utility_gap_vs_exact']:.5f}, max_gap={s['max_utility_gap_vs_exact']:.5f}, "
                f"opt_rate={s['exact_utility_match_rate']:.2f}, set_match={s['exact_set_match_rate']:.2f}) | "
                f"EvF1={s['average_evidence_f1']:.3f} PairRec={s['average_supporting_pair_recall']:.3f} "
                f"ParaRec={s['average_supporting_paragraph_recall']:.3f} | "
                f"words={s['average_selected_words']:.1f} sel_t={s['average_selection_latency_seconds']:.5f}s"
            )


if __name__ == "__main__":
    main()
