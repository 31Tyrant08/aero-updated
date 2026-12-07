"""Step 4 targeted real-LLM evaluation with checkpoint/resume and Holm-corrected stats."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluation.metrics import (
    compute_exact_match,
    compute_evidence_metrics,
    compute_supporting_pair_recall,
    compute_supporting_paragraph_recall,
    compute_token_f1,
)
from experiments.evaluation.run_evaluation import create_question_pipeline
from experiments.evaluation.statistical_analysis import analyze_multiple_pairs
from experiments.evaluation.step4_selection_eval import (
    _score_selection,
    _supporting_facts_for,
)
from src.aeos import budget_matched_selection, select_chunks, standard_rag_selection
from src.chunking import Chunk
from src.config import Settings
from src.coverage_aeos import select_chunks_coverage
from src.embeddings import Embedder
from src.evaluation_dataset import EvaluationExample, load_evaluation_dataset
from src.exact_optimizer import candidates_from_results, evaluate_subset, optimize_exact
from src.llm import generate_answer
from src.search_optimizers import beam_search_aeos, swap_search_aeos
from src.sentence_aeos import build_sentence_candidates, select_sentence_aeos
from src.vector_store import SearchResult

DEFAULT_DATASET = PROJECT_ROOT / "experiments" / "evaluation" / "hotpotqa_stratified_150.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments" / "evaluation" / "step4_llm_150_qwen3.json"
DEFAULT_STATS_OUTPUT = PROJECT_ROOT / "experiments" / "evaluation" / "step4_llm_stats_150.json"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "experiments" / "evaluation" / "step4_llm_checkpoint_150.jsonl"

DEFAULT_TARGET_METHODS = (
    "STANDARD_RAG",
    "BUDGET_MATCHED",
    "GREEDY_AEOS",
    "BEAM_AEOS",
    "SENTENCE_AEOS",
)


def _select_for_method(
    method: str,
    example: EvaluationExample,
    retrieved: list[SearchResult],
    query_embedding,
    cand_embeddings,
    candidates,
    paragraphs_by_title: dict[str, str] | None,
    embedder: Embedder,
    max_words: int,
    redundancy_weight: float,
    beam_width: int,
    coverage_weight: float,
    input_words: int,
) -> tuple[list[SearchResult], dict]:
    """Run selection for one method on the shared retrieved pool and score evidence."""
    supporting_facts = _supporting_facts_for(example)

    if method == "STANDARD_RAG":
        t0 = perf_counter()
        sel = standard_rag_selection(retrieved)
        elapsed = perf_counter() - t0
        util = evaluate_subset(candidates, redundancy_weight).utility if candidates else 0.0
        selected_results = list(sel.selected_chunks)
        extra = {"selected_chunk_ids": [c.chunk.number for c in selected_results]}
    elif method == "BUDGET_MATCHED":
        t0 = perf_counter()
        sel = budget_matched_selection(retrieved, max_words)
        elapsed = perf_counter() - t0
        selected_results = list(sel.selected_chunks)
        sel_set = set(selected_results)
        util = evaluate_subset(
            [c for c in candidates if c.result in sel_set], redundancy_weight
        ).utility
        extra = {"selected_chunk_ids": [c.chunk.number for c in selected_results]}
    elif method == "GREEDY_AEOS":
        t0 = perf_counter()
        if retrieved and cand_embeddings is not None:
            sel = select_chunks(
                example.question, retrieved, cand_embeddings, max_words, redundancy_weight
            )
            selected_results = list(sel.selected_chunks)
        else:
            selected_results = []
        elapsed = perf_counter() - t0
        sel_set = set(selected_results)
        util = evaluate_subset(
            [c for c in candidates if c.result in sel_set], redundancy_weight
        ).utility
        extra = {"selected_chunk_ids": [c.chunk.number for c in selected_results]}
    elif method == "EXACT_AEOS":
        t0 = perf_counter()
        res = optimize_exact(candidates, max_words, redundancy_weight)
        elapsed = perf_counter() - t0
        selected_results = [c.result for c in res.selected_candidates]
        util = res.breakdown.utility
        extra = {"selected_chunk_ids": [c.chunk.number for c in selected_results]}
    elif method == "BEAM_AEOS":
        t0 = perf_counter()
        res = beam_search_aeos(candidates, max_words, redundancy_weight, beam_width=beam_width)
        elapsed = perf_counter() - t0
        selected_results = [c.result for c in res.selected_candidates]
        util = res.breakdown.utility
        extra = {"selected_chunk_ids": [c.chunk.number for c in selected_results], "beam_width": beam_width}
    elif method == "SWAP_AEOS":
        t0 = perf_counter()
        res = swap_search_aeos(candidates, max_words, redundancy_weight)
        elapsed = perf_counter() - t0
        selected_results = [c.result for c in res.selected_candidates]
        util = res.breakdown.utility
        extra = {"selected_chunk_ids": [c.chunk.number for c in selected_results]}
    elif method == "SENTENCE_AEOS":
        t0 = perf_counter()
        sent_cands = (
            build_sentence_candidates(
                query_embedding[0], retrieved, embedder, paragraphs_by_title
            )
            if retrieved
            else []
        )
        sel = select_sentence_aeos(example.question, sent_cands, max_words, redundancy_weight)
        elapsed = perf_counter() - t0
        selected_results = [
            SearchResult(
                chunk=Chunk(text=s.text, source=s.source, number=s.sent_idx + 1),
                score=s.relevance,
            )
            for s in sel.selected_sentences
        ]
        util = sel.utility
        extra = {
            "sentence_candidate_count": sel.candidate_count,
            "selected_sentences": [
                {
                    "source": s.source,
                    "sent_idx": s.sent_idx,
                    "word_count": s.word_count,
                }
                for s in sel.selected_sentences
            ],
        }
    elif method == "COVERAGE_AEOS":
        t0 = perf_counter()
        if retrieved and cand_embeddings is not None:
            sel = select_chunks_coverage(
                example.question,
                retrieved,
                cand_embeddings,
                max_words,
                redundancy_weight,
                coverage_weight=coverage_weight,
            )
            selected_results = list(sel.selected_chunks)
            util = sel.breakdown.utility
            distinct_sources = sel.breakdown.distinct_sources
        else:
            selected_results = []
            util = 0.0
            distinct_sources = 0
        elapsed = perf_counter() - t0
        sel_set = set(selected_results)
        base_aeos_util = evaluate_subset(
            [c for c in candidates if c.result in sel_set], redundancy_weight
        ).utility
        extra = {
            "selected_chunk_ids": [c.chunk.number for c in selected_results],
            "base_aeos_utility": base_aeos_util,
            "distinct_sources": distinct_sources,
            "coverage_weight": coverage_weight,
        }
    else:
        raise ValueError(f"Unsupported Step 4 LLM evaluation method: {method}")

    selected_pairs = [(r.chunk.source, r.chunk.text) for r in selected_results]
    ev_metrics = _score_selection(
        selected_pairs,
        supporting_facts,
        example.context_paragraphs,
        input_words,
        util,
        elapsed,
        extra,
    )
    return selected_results, ev_metrics


def _aggregate_llm_subset(runs: list[dict], methods: tuple[str, ...]) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for method in methods:
        recs = [r for r in runs if r["mode"] == method]
        if not recs:
            continue
        n = len(recs)
        valid = [r for r in recs if r.get("status") == "ok" and r.get("exact_match") is not None]
        nv = len(valid)
        stats[method] = {
            "count": n,
            "valid_llm_count": nv,
            "failed_llm_count": n - nv,
            "average_exact_match": (
                sum(r["exact_match"] for r in valid) / nv if nv else 0.0
            ),
            "average_token_f1": (
                sum(r["token_f1"] for r in valid) / nv if nv else 0.0
            ),
            "average_evidence_precision": sum(r["evidence_precision"] for r in recs) / n,
            "average_evidence_recall": sum(r["evidence_recall"] for r in recs) / n,
            "average_evidence_f1": sum(r["evidence_f1"] for r in recs) / n,
            "average_supporting_pair_recall": sum(r["supporting_pair_recall"] for r in recs) / n,
            "average_supporting_paragraph_recall": sum(
                r["supporting_paragraph_recall"] for r in recs
            )
            / n,
            "average_utility": sum(r["utility"] for r in recs) / n,
            "average_selected_words": sum(r["selected_word_count"] for r in recs) / n,
            "average_reduction_percentage": sum(r["reduction_percentage"] for r in recs) / n,
            "average_selection_latency_seconds": sum(
                r["selection_latency_seconds"] for r in recs
            )
            / n,
            "average_generation_latency_seconds": (
                sum(r["generation_latency_seconds"] for r in valid) / nv if nv else 0.0
            ),
        }
    return stats


def _aggregate_llm_grouped(
    runs: list[dict], group_field: str, methods: tuple[str, ...]
) -> dict[str, dict]:
    groups = sorted({str(r.get(group_field) or "unknown") for r in runs})
    return {
        g: _aggregate_llm_subset(
            [r for r in runs if str(r.get(group_field) or "unknown") == g], methods
        )
        for g in groups
    }


def _load_checkpoint(checkpoint_path: Path | None) -> dict[tuple[str, str], dict]:
    """Load successful `(example_id, mode)` records from JSONL checkpoint."""
    completed: dict[tuple[str, str], dict] = {}
    if checkpoint_path is None or not checkpoint_path.exists():
        return completed
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("status") == "ok":
            key = (str(row.get("example_id") or ""), str(row.get("mode") or ""))
            completed[key] = row
    return completed


def _append_checkpoint(checkpoint_path: Path | None, record: dict) -> None:
    if checkpoint_path is None:
        return
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def run_step4_llm_eval(
    dataset_path: Path,
    settings: Settings,
    methods: tuple[str, ...] = DEFAULT_TARGET_METHODS,
    top_k: int = 5,
    max_words: int = 240,
    redundancy_weight: float = 0.25,
    beam_width: int = 4,
    coverage_weight: float = 0.25,
    seed: int = 42,
    max_retries: int = 2,
    limit: int | None = None,
    checkpoint_path: Path | None = None,
    answer_fn: Callable[[str, list[SearchResult], Settings], str] = generate_answer,
) -> dict:
    """Run targeted real-LLM evaluation over shared retrieved pools with checkpointing."""
    dataset = load_evaluation_dataset(dataset_path)
    examples = dataset.examples[:limit] if limit is not None else dataset.examples
    shared_embedder = Embedder(settings.embedding_model)
    default_data_dir = PROJECT_ROOT / "data"

    completed_cache = _load_checkpoint(checkpoint_path)
    runs: list[dict] = []
    failures: list[dict] = []

    total = len(examples)
    for idx, example in enumerate(examples, start=1):
        # Fast-path skip pipeline creation when all methods for this question are cached
        ex_key_id = example.example_id or example.question
        if all((ex_key_id, m) in completed_cache for m in methods):
            for m in methods:
                runs.append(completed_cache[(ex_key_id, m)])
            continue

        pipeline = create_question_pipeline(example, settings, default_data_dir, shared_embedder)
        query_embedding = pipeline.embedder.encode([example.question])
        retrieved = pipeline.store.search(query_embedding, top_k)
        input_words = sum(len(item.chunk.text.split()) for item in retrieved)
        retrieved_ids = [item.chunk.number for item in retrieved]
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
        candidates = candidates_from_results(retrieved, cand_embeddings) if retrieved else []

        for method in methods:
            cache_key = (ex_key_id, method)
            if cache_key in completed_cache:
                runs.append(completed_cache[cache_key])
                continue

            selected_results, ev_metrics = _select_for_method(
                method,
                example,
                retrieved,
                query_embedding,
                cand_embeddings,
                candidates,
                paragraphs_by_title,
                shared_embedder,
                max_words,
                redundancy_weight,
                beam_width,
                coverage_weight,
                input_words,
            )

            answer = ""
            gen_latency = 0.0
            status = "ok"
            error_msg = None
            last_exc: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    t0 = perf_counter()
                    answer = answer_fn(example.question, selected_results, settings)
                    gen_latency = perf_counter() - t0
                    last_exc = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
            if last_exc is not None:
                status = "error"
                error_msg = f"{type(last_exc).__name__}: {last_exc}"
                failures.append(
                    {
                        "example_id": ex_key_id,
                        "mode": method,
                        "error": error_msg,
                    }
                )

            record = {
                "example_id": ex_key_id,
                "question": example.question,
                "reference_answer": example.reference_answer,
                "level": example.level or "unknown",
                "question_type": example.question_type or "unknown",
                "mode": method,
                "status": status,
                "error": error_msg,
                "retrieved_chunk_ids": retrieved_ids,
                "input_word_count": input_words,
                "answer": answer,
                "exact_match": (
                    compute_exact_match(answer, example.reference_answer)
                    if status == "ok"
                    else None
                ),
                "token_f1": (
                    compute_token_f1(answer, example.reference_answer)
                    if status == "ok"
                    else None
                ),
                "generation_latency_seconds": gen_latency if status == "ok" else None,
                **ev_metrics,
            }
            runs.append(record)
            _append_checkpoint(checkpoint_path, record)
            if status == "ok":
                completed_cache[cache_key] = record

        if idx % 10 == 0 or idx == total:
            print(f"Progress: {idx}/{total} questions processed ({len(failures)} failures)", flush=True)

    return {
        "dataset": dataset.name,
        "dataset_path": str(dataset_path),
        "num_questions": len(examples),
        "methods": list(methods),
        "selection_only": False,
        "top_k": top_k,
        "max_words": max_words,
        "redundancy_weight": redundancy_weight,
        "beam_width": beam_width,
        "coverage_weight": coverage_weight,
        "seed": seed,
        "llm_settings": {
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "base_url": settings.llm_base_url,
            "temperature": 0,
            "embedding_model": settings.embedding_model,
        },
        "failures": failures,
        "statistics": _aggregate_llm_subset(runs, methods),
        "statistics_by_level": _aggregate_llm_grouped(runs, "level", methods),
        "statistics_by_question_type": _aggregate_llm_grouped(runs, "question_type", methods),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 4 targeted real-LLM evaluation with checkpointing and Holm stats."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stats-output", type=Path, default=DEFAULT_STATS_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-words", type=int, default=240)
    parser.add_argument("--redundancy-weight", type=float, default=0.25)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--coverage-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(DEFAULT_TARGET_METHODS),
        help="Subset of methods to evaluate.",
    )
    args = parser.parse_args()

    settings = Settings(
        embedding_model=os.getenv("AERO_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        llm_provider=os.getenv("AERO_LLM_PROVIDER", "openai"),
        llm_model=os.getenv("AERO_LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M"),
        llm_base_url=os.getenv("AERO_LLM_BASE_URL", "http://localhost:11434/v1"),
        openai_api_key=os.getenv("OPENAI_API_KEY", "ollama"),
        aeos_max_words=args.max_words,
        aeos_redundancy_weight=args.redundancy_weight,
    )

    methods = tuple(args.methods)
    payload = run_step4_llm_eval(
        args.dataset,
        settings=settings,
        methods=methods,
        top_k=args.top_k,
        max_words=args.max_words,
        redundancy_weight=args.redundancy_weight,
        beam_width=args.beam_width,
        coverage_weight=args.coverage_weight,
        seed=args.seed,
        max_retries=args.max_retries,
        limit=args.limit,
        checkpoint_path=args.checkpoint,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    stats_report: dict = {}
    if "BUDGET_MATCHED" in methods:
        pairs_bm = [(m, "BUDGET_MATCHED") for m in methods if m != "BUDGET_MATCHED"]
        if pairs_bm:
            stats_report["vs_BUDGET_MATCHED"] = analyze_multiple_pairs(
                payload, pairs_bm, n_resamples=2000, seed=args.seed
            )
    if "GREEDY_AEOS" in methods:
        pairs_gr = [
            (m, "GREEDY_AEOS") for m in methods if m not in {"GREEDY_AEOS", "BUDGET_MATCHED"}
        ]
        if pairs_gr:
            stats_report["vs_GREEDY_AEOS"] = analyze_multiple_pairs(
                payload, pairs_gr, n_resamples=2000, seed=args.seed
            )
    if "STANDARD_RAG" in methods:
        pairs_std = [(m, "STANDARD_RAG") for m in methods if m != "STANDARD_RAG"]
        if pairs_std:
            stats_report["vs_STANDARD_RAG"] = analyze_multiple_pairs(
                payload, pairs_std, n_resamples=2000, seed=args.seed
            )

    args.stats_output.write_text(json.dumps(stats_report, indent=2), encoding="utf-8")
    print(f"Saved Step 4 LLM results ({payload['num_questions']} Qs) to: {args.output}")
    print(f"Saved Holm-corrected LLM stats to: {args.stats_output}")
    print(f"Failures: {len(payload['failures'])}")
    for method, s in payload["statistics"].items():
        print(
            f"  {method:15s}: EM={s['average_exact_match']:.3f} F1={s['average_token_f1']:.3f} "
            f"EvF1={s['average_evidence_f1']:.3f} PairRec={s['average_supporting_pair_recall']:.3f} "
            f"ParaRec={s['average_supporting_paragraph_recall']:.3f} "
            f"words={s['average_selected_words']:.1f} gen_t={s['average_generation_latency_seconds']:.2f}s "
            f"valid={s['valid_llm_count']}/{s['count']}"
        )


if __name__ == "__main__":
    main()
