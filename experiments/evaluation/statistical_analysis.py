"""Statistical analysis for paired AERO evaluation comparisons.

Computes paired bootstrap confidence intervals, exact McNemar's tests for paired
binary outcomes (Exact Match, Supporting-Pair Recall), and Wilcoxon signed-rank
tests for paired continuous metrics with effect sizes.
"""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluation.metrics import (
    compute_supporting_pair_recall,
    compute_supporting_paragraph_recall,
)
from src.chunking import split_documents
from src.evaluation_dataset import EvaluationExample, load_evaluation_dataset


class StatisticalAnalysisError(ValueError):
    """Raised when evaluation results cannot be parsed or paired safely."""


@dataclass(frozen=True)
class BootstrapResult:
    """Paired bootstrap summary and 95% percentile confidence intervals."""

    n: int
    mean_a: float
    ci_a: tuple[float, float]
    mean_b: float
    ci_b: tuple[float, float]
    mean_diff: float
    ci_diff: tuple[float, float]
    cohens_dz: float


@dataclass(frozen=True)
class McNemarResult:
    """Exact paired McNemar test result for binary outcomes."""

    n: int
    n_11: int
    n_10: int
    n_01: int
    n_00: int
    discordant: int
    p_value: float
    chi2_corrected: float | None
    risk_difference: float
    odds_ratio_haldane: float
    applicable: bool
    reason: str | None = None


@dataclass(frozen=True)
class WilcoxonResult:
    """Paired Wilcoxon signed-rank test result for continuous metrics."""

    n: int
    n_nonzero: int
    statistic: float
    p_value: float
    mean_diff: float
    median_diff: float
    rank_biserial_r: float
    cohens_dz: float
    applicable: bool
    reason: str | None = None


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _record_key(record: dict) -> str:
    ex_id = record.get("example_id")
    if isinstance(ex_id, str) and ex_id.strip():
        return ex_id.strip()
    question = record.get("question")
    if isinstance(question, str) and question.strip():
        return " ".join(question.lower().split())
    raise StatisticalAnalysisError("Record is missing both 'example_id' and 'question'.")


def extract_mode_records(
    payload: dict,
    mode: str,
    lambda_value: float | None = None,
) -> list[dict]:
    """Extract normalized per-question records for `mode` from evaluation or sensitivity JSON."""
    if not isinstance(payload, dict):
        raise StatisticalAnalysisError("Results root must be a JSON object.")

    if isinstance(payload.get("runs"), list):
        records = [
            r for r in payload["runs"]
            if isinstance(r, dict) and str(r.get("mode", "")).upper() == mode.upper()
        ]
        if not records:
            raise StatisticalAnalysisError(f"Mode '{mode}' not found in 'runs'.")
        return records

    if "lambda_runs" in payload:
        upper_mode = mode.upper()
        if upper_mode == "BUDGET_MATCHED":
            bm = payload.get("budget_matched_runs")
            if not isinstance(bm, list) or not bm:
                raise StatisticalAnalysisError("'budget_matched_runs' missing or empty.")
            return [dict(r, mode="BUDGET_MATCHED") for r in bm if isinstance(r, dict)]

        if upper_mode not in {"GREEDY_AEOS", "EXACT_AEOS"}:
            raise StatisticalAnalysisError(
                f"Mode '{mode}' not available in lambda_sensitivity payload."
            )
        lambda_runs = payload["lambda_runs"]
        if not isinstance(lambda_runs, dict) or not lambda_runs:
            raise StatisticalAnalysisError("'lambda_runs' missing or empty.")
        key = str(lambda_value) if lambda_value is not None else next(iter(lambda_runs))
        if key not in lambda_runs:
            raise StatisticalAnalysisError(f"Lambda '{key}' not found in 'lambda_runs'.")
        extracted = []
        for entry in lambda_runs[key]:
            if not isinstance(entry, dict) or upper_mode not in entry:
                continue
            merged = {
                "example_id": entry.get("example_id"),
                "question": entry.get("question"),
                "retrieved_chunk_ids": entry.get("retrieved_chunk_ids"),
                "input_word_count": entry.get("input_word_count"),
                "mode": upper_mode,
                **entry[upper_mode],
            }
            extracted.append(merged)
        if not extracted:
            raise StatisticalAnalysisError(f"No records found for '{mode}' at lambda={key}.")
        return extracted

    raise StatisticalAnalysisError("Unrecognized results JSON format.")


def enrich_supporting_pair_recall(
    records: list[dict],
    examples_by_key: dict[str, EvaluationExample],
) -> list[dict]:
    """Backfill `supporting_pair_recall` and `supporting_paragraph_recall` when absent."""
    enriched: list[dict] = []
    chunk_cache: dict[str, dict[int, tuple[str, str]]] = {}

    for rec in records:
        has_pair = _is_finite_number(rec.get("supporting_pair_recall"))
        has_para = _is_finite_number(rec.get("supporting_paragraph_recall"))
        if has_pair and has_para:
            enriched.append(rec)
            continue

        key = _record_key(rec)
        example = examples_by_key.get(key)
        selected_ids = rec.get("selected_chunk_ids")
        if example is None or not isinstance(selected_ids, list):
            enriched.append(rec)
            continue

        supporting_facts = example.supporting_facts or []
        if not supporting_facts and example.relevant_source_information:
            supporting_facts = [{"title": "", "text": example.relevant_source_information}]

        if key not in chunk_cache:
            if example.context_paragraphs:
                docs = [
                    (p["title"], p["text"])
                    for p in example.context_paragraphs
                    if isinstance(p, dict) and "title" in p and "text" in p
                ]
                chunks = split_documents(docs) if docs else []
                chunk_cache[key] = {c.number: (c.source, c.text) for c in chunks}
            else:
                chunk_cache[key] = {}

        chunk_map = chunk_cache[key]
        if not chunk_map and selected_ids:
            enriched.append(rec)
            continue

        selected_pairs = [chunk_map[cid] for cid in selected_ids if cid in chunk_map]
        if len(selected_pairs) != len(selected_ids):
            enriched.append(rec)
            continue

        updated = dict(rec)
        if not has_pair:
            updated["supporting_pair_recall"] = compute_supporting_pair_recall(
                selected_pairs, supporting_facts, example.context_paragraphs
            )
        if not has_para:
            updated["supporting_paragraph_recall"] = compute_supporting_paragraph_recall(
                selected_pairs, supporting_facts, example.context_paragraphs
            )
        enriched.append(updated)

    return enriched


def align_paired_records(
    records_a: list[dict], records_b: list[dict]
) -> tuple[list[tuple[dict, dict]], dict[str, int]]:
    """Pair records from two modes strictly on identical question identifiers."""
    map_a: dict[str, dict] = {}
    for rec in records_a:
        key = _record_key(rec)
        if key not in map_a:
            map_a[key] = rec

    map_b: dict[str, dict] = {}
    for rec in records_b:
        key = _record_key(rec)
        if key not in map_b:
            map_b[key] = rec

    shared_keys = [k for k in map_a if k in map_b]
    pairs = [(map_a[k], map_b[k]) for k in shared_keys]
    counts = {
        "n_total_a": len(map_a),
        "n_total_b": len(map_b),
        "n_paired": len(pairs),
        "unmatched_a": len(map_a) - len(shared_keys),
        "unmatched_b": len(map_b) - len(shared_keys),
    }
    return pairs, counts


def extract_paired_values(
    pairs: list[tuple[dict, dict]], metric: str
) -> tuple[np.ndarray, np.ndarray]:
    """Extract aligned finite numeric arrays for `metric`, skipping invalid entries."""
    vals_a: list[float] = []
    vals_b: list[float] = []
    for rec_a, rec_b in pairs:
        a = rec_a.get(metric)
        b = rec_b.get(metric)
        if _is_finite_number(a) and _is_finite_number(b):
            vals_a.append(float(a))
            vals_b.append(float(b))
    return np.asarray(vals_a, dtype="float64"), np.asarray(vals_b, dtype="float64")


def _cohens_dz(diffs: np.ndarray) -> float:
    if len(diffs) < 2:
        return 0.0
    std = float(np.std(diffs, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(diffs)) / std


def paired_bootstrap_ci(
    values_a: np.ndarray | list[float],
    values_b: np.ndarray | list[float],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapResult:
    """Compute paired bootstrap percentile confidence intervals for A, B, and (A - B)."""
    arr_a = np.asarray(values_a, dtype="float64")
    arr_b = np.asarray(values_b, dtype="float64")
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or len(arr_a) == 0:
        raise StatisticalAnalysisError("Paired arrays must be 1D, non-empty, and equal length.")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1).")

    n = len(arr_a)
    diffs = arr_a - arr_b
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    mean_diff = float(np.mean(diffs))

    if n == 1:
        return BootstrapResult(
            n=1,
            mean_a=mean_a,
            ci_a=(mean_a, mean_a),
            mean_b=mean_b,
            ci_b=(mean_b, mean_b),
            mean_diff=mean_diff,
            ci_diff=(mean_diff, mean_diff),
            cohens_dz=0.0,
        )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_a = np.mean(arr_a[idx], axis=1)
    boot_b = np.mean(arr_b[idx], axis=1)
    boot_diff = boot_a - boot_b

    alpha = (1.0 - confidence) * 50.0
    low, high = alpha, 100.0 - alpha

    return BootstrapResult(
        n=n,
        mean_a=mean_a,
        ci_a=(float(np.percentile(boot_a, low)), float(np.percentile(boot_a, high))),
        mean_b=mean_b,
        ci_b=(float(np.percentile(boot_b, low)), float(np.percentile(boot_b, high))),
        mean_diff=mean_diff,
        ci_diff=(float(np.percentile(boot_diff, low)), float(np.percentile(boot_diff, high))),
        cohens_dz=_cohens_dz(diffs),
    )


def mcnemar_test(
    values_a: np.ndarray | list[float],
    values_b: np.ndarray | list[float],
) -> McNemarResult:
    """Run exact two-sided McNemar's test on paired binary (0/1) outcomes."""
    arr_a = np.asarray(values_a, dtype="float64")
    arr_b = np.asarray(values_b, dtype="float64")
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or len(arr_a) == 0:
        raise StatisticalAnalysisError("Paired arrays must be 1D, non-empty, and equal length.")

    bin_a = np.rint(arr_a).astype(int)
    bin_b = np.rint(arr_b).astype(int)
    if not (
        np.all(np.isin(bin_a, [0, 1]))
        and np.all(np.isin(bin_b, [0, 1]))
        and np.allclose(arr_a, bin_a, atol=1e-9)
        and np.allclose(arr_b, bin_b, atol=1e-9)
    ):
        raise StatisticalAnalysisError("McNemar's test requires binary (0/1) values.")

    n = len(bin_a)
    n_11 = int(np.sum((bin_a == 1) & (bin_b == 1)))
    n_10 = int(np.sum((bin_a == 1) & (bin_b == 0)))
    n_01 = int(np.sum((bin_a == 0) & (bin_b == 1)))
    n_00 = int(np.sum((bin_a == 0) & (bin_b == 0)))
    discordant = n_10 + n_01
    risk_diff = (n_10 - n_01) / n
    odds_ratio_haldane = (n_10 + 0.5) / (n_01 + 0.5)

    if discordant == 0:
        return McNemarResult(
            n=n,
            n_11=n_11,
            n_10=n_10,
            n_01=n_01,
            n_00=n_00,
            discordant=0,
            p_value=1.0,
            chi2_corrected=None,
            risk_difference=0.0,
            odds_ratio_haldane=1.0,
            applicable=False,
            reason="no_discordant_pairs",
        )

    p_value = float(stats.binomtest(min(n_10, n_01), n=discordant, p=0.5, alternative="two-sided").pvalue)
    chi2_corr = ((max(0.0, abs(n_10 - n_01) - 1.0)) ** 2) / discordant
    return McNemarResult(
        n=n,
        n_11=n_11,
        n_10=n_10,
        n_01=n_01,
        n_00=n_00,
        discordant=discordant,
        p_value=p_value,
        chi2_corrected=float(chi2_corr),
        risk_difference=float(risk_diff),
        odds_ratio_haldane=float(odds_ratio_haldane),
        applicable=True,
    )


def wilcoxon_signed_rank_test(
    values_a: np.ndarray | list[float],
    values_b: np.ndarray | list[float],
) -> WilcoxonResult:
    """Run two-sided Wilcoxon signed-rank test on paired continuous scores."""
    arr_a = np.asarray(values_a, dtype="float64")
    arr_b = np.asarray(values_b, dtype="float64")
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or len(arr_a) == 0:
        raise StatisticalAnalysisError("Paired arrays must be 1D, non-empty, and equal length.")

    n = len(arr_a)
    diffs = arr_a - arr_b
    nz_diffs = diffs[np.abs(diffs) > 1e-12]
    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))
    dz = _cohens_dz(diffs)

    if len(nz_diffs) == 0:
        return WilcoxonResult(
            n=n,
            n_nonzero=0,
            statistic=0.0,
            p_value=1.0,
            mean_diff=0.0,
            median_diff=0.0,
            rank_biserial_r=0.0,
            cohens_dz=0.0,
            applicable=False,
            reason="all_differences_zero",
        )

    ranks = stats.rankdata(np.abs(nz_diffs))
    w_plus = float(np.sum(ranks[nz_diffs > 0]))
    w_minus = float(np.sum(ranks[nz_diffs < 0]))
    rank_biserial_r = (w_plus - w_minus) / (w_plus + w_minus)

    res = stats.wilcoxon(nz_diffs, zero_method="wilcox", alternative="two-sided")
    return WilcoxonResult(
        n=n,
        n_nonzero=int(len(nz_diffs)),
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        mean_diff=mean_diff,
        median_diff=median_diff,
        rank_biserial_r=float(rank_biserial_r),
        cohens_dz=dz,
        applicable=True,
    )


def analyze_pair(
    payload: dict,
    mode_a: str,
    mode_b: str,
    dataset_path: Path | None = None,
    lambda_value: float | None = None,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Run paired bootstrap CIs, McNemar, and Wilcoxon comparisons for mode_a vs mode_b."""
    recs_a = extract_mode_records(payload, mode_a, lambda_value=lambda_value)
    recs_b = extract_mode_records(payload, mode_b, lambda_value=lambda_value)

    if dataset_path is not None:
        dataset = load_evaluation_dataset(dataset_path)
        examples_by_key: dict[str, EvaluationExample] = {}
        for ex in dataset.examples:
            if ex.example_id:
                examples_by_key[ex.example_id.strip()] = ex
            examples_by_key[" ".join(ex.question.lower().split())] = ex
        recs_a = enrich_supporting_pair_recall(recs_a, examples_by_key)
        recs_b = enrich_supporting_pair_recall(recs_b, examples_by_key)

    pairs, alignment = align_paired_records(recs_a, recs_b)
    if not pairs:
        raise StatisticalAnalysisError(
            f"No overlapping questions found between '{mode_a}' and '{mode_b}'."
        )

    bootstrap_metrics = (
        "evidence_precision",
        "evidence_recall",
        "evidence_f1",
        "supporting_pair_recall",
        "supporting_paragraph_recall",
        "exact_match",
        "token_f1",
    )
    bootstrap_results: dict[str, dict] = {}
    for metric in bootstrap_metrics:
        va, vb = extract_paired_values(pairs, metric)
        if len(va) > 0:
            bootstrap_results[metric] = asdict(
                paired_bootstrap_ci(va, vb, n_resamples=n_resamples, seed=seed)
            )

    mcnemar_results: dict[str, dict] = {}
    for metric in ("exact_match", "supporting_pair_recall", "supporting_paragraph_recall"):
        va, vb = extract_paired_values(pairs, metric)
        if len(va) > 0:
            mcnemar_results[metric] = asdict(mcnemar_test(va, vb))

    wilcoxon_results: dict[str, dict] = {}
    for metric in (
        "token_f1",
        "evidence_precision",
        "evidence_recall",
        "evidence_f1",
        "selected_word_count",
        "utility",
    ):
        va, vb = extract_paired_values(pairs, metric)
        if len(va) > 0:
            wilcoxon_results[metric] = asdict(wilcoxon_signed_rank_test(va, vb))

    return {
        "mode_a": mode_a,
        "mode_b": mode_b,
        "lambda_value": lambda_value,
        "alignment": alignment,
        "bootstrap_ci_95": bootstrap_results,
        "mcnemar": mcnemar_results,
        "wilcoxon": wilcoxon_results,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni correction preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, (m - rank) * float(p_val))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def analyze_multiple_pairs(
    payload: dict,
    pairs_to_compare: list[tuple[str, str]],
    dataset_path: Path | None = None,
    lambda_value: float | None = None,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Run analyze_pair across multiple mode pairs and attach Holm-adjusted p-values per family."""
    reports = [
        analyze_pair(
            payload,
            mode_a,
            mode_b,
            dataset_path=dataset_path,
            lambda_value=lambda_value,
            n_resamples=n_resamples,
            seed=seed,
        )
        for mode_a, mode_b in pairs_to_compare
    ]

    for family_key in ("mcnemar", "wilcoxon"):
        metrics_present = sorted(
            {metric for rep in reports for metric in rep[family_key].keys()}
        )
        for metric in metrics_present:
            applicable_indices = [
                idx
                for idx, rep in enumerate(reports)
                if metric in rep[family_key] and rep[family_key][metric].get("applicable", False)
            ]
            if not applicable_indices:
                for rep in reports:
                    if metric in rep[family_key]:
                        rep[family_key][metric]["p_value_holm"] = rep[family_key][metric]["p_value"]
                continue
            raw_ps = [reports[idx][family_key][metric]["p_value"] for idx in applicable_indices]
            adj_ps = holm_bonferroni(raw_ps)
            for idx, adj_p in zip(applicable_indices, adj_ps):
                reports[idx][family_key][metric]["p_value_holm"] = adj_p
            for idx, rep in enumerate(reports):
                if metric in rep[family_key] and "p_value_holm" not in rep[family_key][metric]:
                    rep[family_key][metric]["p_value_holm"] = rep[family_key][metric]["p_value"]

    return {
        "num_comparisons": len(reports),
        "correction_method": "holm_bonferroni",
        "comparisons": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired statistical analysis for AERO results.")
    parser.add_argument("--results", type=Path, required=True, help="Path to saved results JSON.")
    parser.add_argument("--mode-a", required=True, help="Primary mode (e.g. GREEDY_AEOS).")
    parser.add_argument("--mode-b", required=True, help="Baseline mode (e.g. BUDGET_MATCHED).")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional dataset JSON to backfill supporting_pair_recall for older result files.",
    )
    parser.add_argument(
        "--lambda-value",
        type=float,
        default=None,
        help="Lambda value when analyzing lambda_sensitivity_50.json.",
    )
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    try:
        payload = json.loads(args.results.read_text(encoding="utf-8"))
        report = analyze_pair(
            payload,
            args.mode_a,
            args.mode_b,
            dataset_path=args.dataset,
            lambda_value=args.lambda_value,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
    except (OSError, json.JSONDecodeError, StatisticalAnalysisError, ValueError) as error:
        print(f"Error: {error}")
        return

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    align = report["alignment"]
    print(
        f"=== Statistical Comparison: {report['mode_a']} vs {report['mode_b']} "
        f"(n_paired={align['n_paired']}) ==="
    )
    print("\nPaired Bootstrap 95% CIs:")
    for metric, res in report["bootstrap_ci_95"].items():
        print(
            f"  {metric:24s} (n={res['n']}): "
            f"A={res['mean_a']:.4f} [{res['ci_a'][0]:.4f}, {res['ci_a'][1]:.4f}] | "
            f"B={res['mean_b']:.4f} [{res['ci_b'][0]:.4f}, {res['ci_b'][1]:.4f}] | "
            f"diff={res['mean_diff']:+.4f} [{res['ci_diff'][0]:+.4f}, {res['ci_diff'][1]:+.4f}] | "
            f"dz={res['cohens_dz']:+.3f}"
        )

    print("\nMcNemar's Exact Tests (Binary):")
    for metric, res in report["mcnemar"].items():
        status = f"p={res['p_value']:.4f}" if res["applicable"] else f"N/A ({res['reason']})"
        print(
            f"  {metric:24s} (n={res['n']}): "
            f"n10={res['n_10']}, n01={res['n_01']} (disc={res['discordant']}) | "
            f"{status} | risk_diff={res['risk_difference']:+.4f} | OR_haldane={res['odds_ratio_haldane']:.3f}"
        )

    print("\nWilcoxon Signed-Rank Tests (Continuous):")
    for metric, res in report["wilcoxon"].items():
        status = (
            f"W={res['statistic']:.1f}, p={res['p_value']:.4f}"
            if res["applicable"]
            else f"N/A ({res['reason']})"
        )
        print(
            f"  {metric:24s} (n={res['n']}, nz={res['n_nonzero']}): "
            f"{status} | mean_diff={res['mean_diff']:+.4f} | r={res['rank_biserial_r']:+.3f} | dz={res['cohens_dz']:+.3f}"
        )


if __name__ == "__main__":
    main()
