"""Exact subset selection for small AEOS research experiments."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .vector_store import SearchResult


@dataclass(frozen=True)
class CandidateChunk:
    """A chunk candidate with the values needed by the exact optimizer."""

    result: SearchResult
    relevance: float
    embedding: np.ndarray
    word_cost: int


@dataclass(frozen=True)
class UtilityBreakdown:
    """Explain the utility of a candidate subset."""

    utility: float
    relevance_contribution: float
    redundancy_penalty: float
    total_words: int


@dataclass(frozen=True)
class ExactSelectionResult:
    """The best feasible subset and its explained utility."""

    selected_candidates: list[CandidateChunk]
    breakdown: UtilityBreakdown


def candidates_from_results(
    results: list[SearchResult], embeddings: np.ndarray
) -> list[CandidateChunk]:
    """Create exact-optimizer candidates from FAISS results and embeddings."""
    if len(results) != len(embeddings):
        raise ValueError("Each retrieved chunk must have one embedding")
    return [
        CandidateChunk(
            result=result,
            relevance=result.score,
            embedding=np.asarray(embedding, dtype="float32"),
            word_cost=len(result.chunk.text.split()),
        )
        for result, embedding in zip(results, embeddings)
    ]


def evaluate_subset(
    candidates: list[CandidateChunk], redundancy_weight: float
) -> UtilityBreakdown:
    """Calculate relevance minus pairwise cosine-redundancy penalty."""
    if redundancy_weight < 0:
        raise ValueError("redundancy_weight cannot be negative")
    if not candidates:
        return UtilityBreakdown(0.0, 0.0, 0.0, 0)

    embeddings = np.stack([candidate.embedding for candidate in candidates]).astype("float32")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Candidate embeddings cannot contain zero vectors")
    normalized = embeddings / norms

    relevance = sum(candidate.relevance for candidate in candidates)
    pairwise_redundancy = sum(
        max(0.0, float(np.dot(normalized[first], normalized[second])))
        for first, second in combinations(range(len(candidates)), 2)
    )
    penalty = redundancy_weight * pairwise_redundancy
    words = sum(candidate.word_cost for candidate in candidates)
    return UtilityBreakdown(relevance - penalty, relevance, penalty, words)


def optimize_exact(
    candidates: list[CandidateChunk], max_words: int, redundancy_weight: float
) -> ExactSelectionResult:
    """Enumerate all feasible subsets and return the highest-utility subset.

    This is intentionally exponential and is appropriate only for small Top-K
    candidate sets used in research experiments.
    """
    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")
    if redundancy_weight < 0:
        raise ValueError("redundancy_weight cannot be negative")

    best_candidates: list[CandidateChunk] = []
    best_breakdown = evaluate_subset([], redundancy_weight)
    best_mask = 0
    for mask in range(1, 1 << len(candidates)):
        subset = [
            candidate for index, candidate in enumerate(candidates) if mask & (1 << index)
        ]
        if sum(candidate.word_cost for candidate in subset) > max_words:
            continue
        breakdown = evaluate_subset(subset, redundancy_weight)
        if (
            breakdown.utility > best_breakdown.utility + 1e-9
            or (
                abs(breakdown.utility - best_breakdown.utility) <= 1e-9
                and mask < best_mask
            )
        ):
            best_candidates = subset
            best_breakdown = breakdown
            best_mask = mask

    return ExactSelectionResult(best_candidates, best_breakdown)
