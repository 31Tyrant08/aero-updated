"""Selection-only evaluation comparing existing methods with SENTENCE_AEOS and COVERAGE_AEOS."""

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
from src.aeos import budget_matched_selection, select_chunks, standard_rag_selection
from src.config import Settings
from src.coverage_aeos import select_chunks_coverage
from src.embeddings import Embedder
from src.evaluation_dataset import EvaluationExample, load_evaluation_dataset
from src.exact_optimizer import candidates_from_results, evaluate_subset, optimize_exact
from src.sentence_aeos import build_sentence_candidates, select_sentence_aeos

DEFAULT_DATASET = PROJECT_ROOT / "experiments" / "evaluation" / "hotpotqa_sample_50.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments" / "evaluation" / "objective_gap_50.json"
METHODS = (
    "STANDARD_RAG",
    "BUDGET_MATCHED",
    "GREEDY_AEOS",
    "EXACT_AEOS",
    "SENTENCE_AEOS",
    "COVERAGE_AEOS",
)


def _supporting_facts_for(example: EvaluationExample) -> list[dict]:
    if example.supporting_facts:
        return example.supporting_facts
    if example.relevant_source_information:
        return [{"title": "", "text": example.relevant_source_information}]
    return []


def _score_selection(
    selected_pairs: list[tuple[str, str]],
    supporting_facts: list[dict],
    context_paragraphs: list[dict] | None,
    input_words: int,
    utility: float,
    selection_latency: float,
    extra: dict | None = None,
) -> dict:
    ev = compute_evidence_metrics(selected_pairs, supporting_facts)
    spr = compute_supporting_pair_recall(selected_pairs, supporting_facts, context_paragraphs)
    spara = compute_supporting_paragraph_recall(
        selected_pairs, supporting_facts, context_paragraphs
    )
    selected_words = sum(len(text.split()) for _, text in selected_pairs)
    reduction = ((input_words - selected_words) / input_words) * 100 if input_words else 0.0
    record = {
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
    if extra:
        record.update(extra)
    return record


def _aggregate(runs: list[dict]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for method in METHODS:
        recs = [r for r in runs if r["mode"] == method]
        if not recs:
            continue
        n = len(recs)
        stats[method] = {
            "average_evidence_precision": sum(r["evidence_precision"] for r in recs) / n,
            "average_evidence_recall": sum(r["evidence_recall"] for r in recs) / n,
            "average_evidence_f1": sum(r["evidence_f1"] for r in recs) / n,
            "average_supporting_pair_recall": sum(r["supporting_pair_recall"] for r in recs) / n,
            "average_supporting_paragraph_recall": sum(
                r["supporting_paragraph_recall"] for r in recs
            ) / n,
            "average_utility": sum(r["utility"] for r in recs) / n,
            "average_selected_words": sum(r["selected_word_count"] for r in recs) / n,
            "average_reduction_percentage": sum(r["reduction_percentage"] for r in recs) / n,
            "average_selection_latency_seconds": sum(
                r["selection_latency_seconds"] for r in recs
            ) / n,
        }
        if method == "COVERAGE_AEOS":
            stats[method]["average_base_aeos_utility"] = (
                sum(r.get("base_aeos_utility", 0.0) for r in recs) / n
            )
            stats[method]["average_distinct_sources"] = (
                sum(r.get("distinct_sources", 0) for r in recs) / n
            )
    return stats


def run_objective_gap_evaluation(
    dataset_path: Path,
    top_k: int = 5,
    max_words: int = 240,
    redundancy_weight: float = 0.25,
    coverage_weight: float = 0.25,
    limit: int | None = None,
) -> dict:
    """Evaluate existing chunk methods alongside SENTENCE_AEOS and COVERAGE_AEOS (no LLM)."""
    dataset = load_evaluation_dataset(dataset_path)
    examples = dataset.examples[:limit] if limit is not None else dataset.examples
    settings = Settings(aeos_max_words=max_words, aeos_redundancy_weight=redundancy_weight)
    shared_embedder = Embedder(settings.embedding_model)
    default_data_dir = PROJECT_ROOT / "data"

    runs: list[dict] = []
    for example in examples:
        pipeline = create_question_pipeline(example, settings, default_data_dir, shared_embedder)
        query_embedding = pipeline.embedder.encode([example.question])
        retrieved = pipeline.store.search(query_embedding, top_k)
        input_words = sum(len(item.chunk.text.split()) for item in retrieved)
        retrieved_ids = [item.chunk.number for item in retrieved]
        supporting_facts = _supporting_facts_for(example)

        paragraphs_by_title = (
            {
                p["title"]: p["text"]
                for p in example.context_paragraphs
                if isinstance(p, dict) and "title" in p and "text" in p
            }
            if example.context_paragraphs
            else None
        )

        cand_embeddings = pipeline._candidate_embeddings(retrieved) if retrieved else None
        candidates = (
            candidates_from_results(retrieved, cand_embeddings) if retrieved else []
        )

        def _append(mode: str, metrics_dict: dict) -> None:
            runs.append(
                {
                    "example_id": example.example_id,
                    "question": example.question,
                    "mode": mode,
                    "retrieved_chunk_ids": retrieved_ids,
                    "input_word_count": input_words,
                    **metrics_dict,
                }
            )

        # 1. STANDARD_RAG
        t0 = perf_counter()
        std_sel = standard_rag_selection(retrieved)
        t_std = perf_counter() - t0
        std_util = evaluate_subset(candidates, redundancy_weight).utility if candidates else 0.0
        _append(
            "STANDARD_RAG",
            _score_selection(
                [(c.chunk.source, c.chunk.text) for c in std_sel.selected_chunks],
                supporting_facts,
                example.context_paragraphs,
                input_words,
                std_util,
                t_std,
                {"selected_chunk_ids": [c.chunk.number for c in std_sel.selected_chunks]},
            ),
        )

        # 2. BUDGET_MATCHED
        t0 = perf_counter()
        bm_sel = budget_matched_selection(retrieved, max_words)
        t_bm = perf_counter() - t0
        bm_set = set(bm_sel.selected_chunks)
        bm_util = evaluate_subset(
            [c for c in candidates if c.result in bm_set], redundancy_weight
        ).utility
        _append(
            "BUDGET_MATCHED",
            _score_selection(
                [(c.chunk.source, c.chunk.text) for c in bm_sel.selected_chunks],
                supporting_facts,
                example.context_paragraphs,
                input_words,
                bm_util,
                t_bm,
                {"selected_chunk_ids": [c.chunk.number for c in bm_sel.selected_chunks]},
            ),
        )

        # 3. GREEDY_AEOS
        t0 = perf_counter()
        if retrieved and cand_embeddings is not None:
            gr_sel = select_chunks(
                example.question, retrieved, cand_embeddings, max_words, redundancy_weight
            )
            gr_chunks = gr_sel.selected_chunks
        else:
            gr_chunks = []
        t_gr = perf_counter() - t0
        gr_set = set(gr_chunks)
        gr_util = evaluate_subset(
            [c for c in candidates if c.result in gr_set], redundancy_weight
        ).utility
        _append(
            "GREEDY_AEOS",
            _score_selection(
                [(c.chunk.source, c.chunk.text) for c in gr_chunks],
                supporting_facts,
                example.context_paragraphs,
                input_words,
                gr_util,
                t_gr,
                {"selected_chunk_ids": [c.chunk.number for c in gr_chunks]},
            ),
        )

        # 4. EXACT_AEOS
        t0 = perf_counter()
        ex_res = optimize_exact(candidates, max_words, redundancy_weight)
        t_ex = perf_counter() - t0
        ex_chunks = [c.result for c in ex_res.selected_candidates]
        _append(
            "EXACT_AEOS",
            _score_selection(
                [(c.chunk.source, c.chunk.text) for c in ex_chunks],
                supporting_facts,
                example.context_paragraphs,
                input_words,
                ex_res.breakdown.utility,
                t_ex,
                {"selected_chunk_ids": [c.chunk.number for c in ex_chunks]},
            ),
        )

        # 5. SENTENCE_AEOS
        t0 = perf_counter()
        sent_cands = build_sentence_candidates(
            query_embedding[0], retrieved, pipeline.embedder, paragraphs_by_title
        )
        sent_res = select_sentence_aeos(
            example.question, sent_cands, max_words=max_words, redundancy_weight=redundancy_weight
        )
        t_sent = perf_counter() - t0
        _append(
            "SENTENCE_AEOS",
            _score_selection(
                [(s.source, s.text) for s in sent_res.selected_sentences],
                supporting_facts,
                example.context_paragraphs,
                input_words,
                sent_res.utility,
                t_sent,
                {
                    "sentence_candidate_count": sent_res.candidate_count,
                    "selected_sentences": [
                        {"source": s.source, "sent_idx": s.sent_idx}
                        for s in sent_res.selected_sentences
                    ],
                },
            ),
        )

        # 6. COVERAGE_AEOS
        t0 = perf_counter()
        if retrieved and cand_embeddings is not None:
            cov_res = select_chunks_coverage(
                example.question,
                retrieved,
                cand_embeddings,
                max_words=max_words,
                redundancy_weight=redundancy_weight,
                coverage_weight=coverage_weight,
            )
            cov_chunks = cov_res.selected_chunks
            cov_util = cov_res.breakdown.utility
            cov_sources = cov_res.breakdown.distinct_sources
        else:
            cov_chunks = []
            cov_util = 0.0
            cov_sources = 0
        t_cov = perf_counter() - t0
        cov_set = set(cov_chunks)
        cov_base_util = evaluate_subset(
            [c for c in candidates if c.result in cov_set], redundancy_weight
        ).utility
        _append(
            "COVERAGE_AEOS",
            _score_selection(
                [(c.chunk.source, c.chunk.text) for c in cov_chunks],
                supporting_facts,
                example.context_paragraphs,
                input_words,
                cov_util,
                t_cov,
                {
                    "selected_chunk_ids": [c.chunk.number for c in cov_chunks],
                    "base_aeos_utility": cov_base_util,
                    "distinct_sources": cov_sources,
                    "coverage_weight": coverage_weight,
                },
            ),
        )

    return {
        "dataset_name": dataset.name,
        "num_questions": len(examples),
        "top_k": top_k,
        "max_words": max_words,
        "redundancy_weight": redundancy_weight,
        "coverage_weight": coverage_weight,
        "selection_only": True,
        "statistics": _aggregate(runs),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run selection-only objective-gap evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-words", type=int, default=240)
    parser.add_argument("--redundancy-weight", type=float, default=0.25)
    parser.add_argument("--coverage-weight", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    payload = run_objective_gap_evaluation(
        args.dataset,
        top_k=args.top_k,
        max_words=args.max_words,
        redundancy_weight=args.redundancy_weight,
        coverage_weight=args.coverage_weight,
        limit=args.limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Saved objective-gap results ({payload['num_questions']} questions, top_k={payload['top_k']}, "
        f"B={payload['max_words']}, lambda={payload['redundancy_weight']}, "
        f"gamma={payload['coverage_weight']}) to: {args.output}"
    )
    for method, s in payload["statistics"].items():
        print(
            f"  {method:15s}: EvP={s['average_evidence_precision']:.3f} "
            f"EvR={s['average_evidence_recall']:.3f} EvF1={s['average_evidence_f1']:.3f} "
            f"PairRec={s['average_supporting_pair_recall']:.3f} "
            f"ParaRec={s['average_supporting_paragraph_recall']:.3f} "
            f"util={s['average_utility']:.4f} words={s['average_selected_words']:.1f} "
            f"red={s['average_reduction_percentage']:.1f}% "
            f"sel_t={s['average_selection_latency_seconds']:.5f}s"
        )


if __name__ == "__main__":
    main()
