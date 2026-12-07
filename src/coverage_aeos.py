"""Coverage-aware experimental AEOS selector rewarding distinct source coverage.

Mathematical formulation for selected subset S <= C:
    U_cov(S) = sum_{i in S} r_i
               + gamma * |G(S)|
               - lambda * sum_{i < j, i,j in S} max(0, cos(e_i, e_j))
subject to:
    sum_{i in S} cost_i <= B,  x_i in {0, 1}
where G(S) = {source(i) : i in S} is the set of distinct source documents
covered by S, gamma >= 0 is `coverage_weight`, and lambda >= 0 is `redundancy_weight`.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .exact_optimizer import CandidateChunk
from .vector_store import SearchResult


@dataclass(frozen=True)
class CoverageUtilityBreakdown:
    """Decomposed coverage-aware utility for a candidate subset."""

    utility: float
    relevance_contribution: float
    coverage_contribution: float
    redundancy_penalty: float
    distinct_sources: int
    total_words: int


@dataclass(frozen=True)
class CoverageSelectionResult:
    """Selected chunks together with coverage utility breakdown and diagnostics."""

    selected_chunks: list[SearchResult]
    breakdown: CoverageUtilityBreakdown
    total_words_before: int
    runtime_seconds: float


def evaluate_coverage_subset(
    candidates: list[CandidateChunk],
    redundancy_weight: float = 0.25,
    coverage_weight: float = 0.25,
) -> CoverageUtilityBreakdown:
    """Evaluate U_cov(S) for a candidate subset."""
    if redundancy_weight < 0:
        raise ValueError("redundancy_weight cannot be negative")
    if coverage_weight < 0:
        raise ValueError("coverage_weight cannot be negative")
    if not candidates:
        return CoverageUtilityBreakdown(0.0, 0.0, 0.0, 0.0, 0, 0)

    embeddings = np.stack([c.embedding for c in candidates]).astype("float32")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Candidate embeddings cannot contain zero vectors")
    normalized = embeddings / norms

    relevance = sum(float(c.relevance) for c in candidates)
    distinct_sources = len({c.result.chunk.source for c in candidates})
    coverage_bonus = coverage_weight * distinct_sources

    pairwise_sim = 0.0
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            pairwise_sim += max(0.0, float(np.dot(normalized[i], normalized[j])))
    penalty = redundancy_weight * pairwise_sim
    total_words = sum(c.word_cost for c in candidates)

    return CoverageUtilityBreakdown(
        utility=relevance + coverage_bonus - penalty,
        relevance_contribution=relevance,
        coverage_contribution=coverage_bonus,
        redundancy_penalty=penalty,
        distinct_sources=distinct_sources,
        total_words=total_words,
    )


def select_chunks_coverage(
    query: str,
    retrieved_chunks: list[SearchResult],
    chunk_embeddings: np.ndarray,
    max_words: int,
    redundancy_weight: float = 0.25,
    coverage_weight: float = 0.25,
) -> CoverageSelectionResult:
    """Greedily maximize U_cov(S) subject to word budget `max_words`.

    At each step, selects the feasible remaining candidate maximizing marginal gain:
        delta(i | S) = r_i + gamma * I[source(i) not in G(S)]
                       - lambda * sum_{j in S} max(0, cos(e_i, e_j))
    """
    if not query.strip():
        raise ValueError("Query cannot be empty")
    if len(retrieved_chunks) != len(chunk_embeddings):
        raise ValueError("Each retrieved chunk must have one embedding")
    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")
    if redundancy_weight < 0:
        raise ValueError("redundancy_weight cannot be negative")
    if coverage_weight < 0:
        raise ValueError("coverage_weight cannot be negative")

    started = perf_counter()
    if not retrieved_chunks:
        return CoverageSelectionResult(
            selected_chunks=[],
            breakdown=CoverageUtilityBreakdown(0.0, 0.0, 0.0, 0.0, 0, 0),
            total_words_before=0,
            runtime_seconds=perf_counter() - started,
        )

    normalized = np.asarray(chunk_embeddings, dtype="float32")
    if normalized.ndim != 2:
        raise ValueError("chunk_embeddings must be a two-dimensional array")
    norms = np.linalg.norm(normalized, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("chunk_embeddings cannot contain zero vectors")
    normalized = normalized / norms

    word_counts = [len(item.chunk.text.split()) for item in retrieved_chunks]
    total_words_before = sum(word_counts)

    selected: list[SearchResult] = []
    selected_indices: list[int] = []
    selected_embeddings: list[np.ndarray] = []
    covered_sources: set[str] = set()
    remaining = list(range(len(retrieved_chunks)))
    words_used = 0

    while remaining:
        best_index: int | None = None
        best_gain = 0.0
        next_remaining: list[int] = []

        for index in remaining:
            if words_used + word_counts[index] > max_words:
                continue
            item = retrieved_chunks[index]
            emb = normalized[index]
            redundancy = sum(
                max(0.0, float(np.dot(emb, chosen))) for chosen in selected_embeddings
            )
            cov_bonus = coverage_weight if item.chunk.source not in covered_sources else 0.0
            gain = item.score + cov_bonus - redundancy_weight * redundancy
            if gain <= 0:
                continue

            next_remaining.append(index)
            if best_index is None or gain > best_gain + 1e-9:
                best_index = index
                best_gain = gain

        if best_index is None:
            break

        chosen_item = retrieved_chunks[best_index]
        selected.append(chosen_item)
        selected_indices.append(best_index)
        selected_embeddings.append(normalized[best_index])
        covered_sources.add(chosen_item.chunk.source)
        words_used += word_counts[best_index]
        remaining = [idx for idx in next_remaining if idx != best_index]

    selected_candidates = [
        CandidateChunk(
            result=retrieved_chunks[idx],
            relevance=retrieved_chunks[idx].score,
            embedding=normalized[idx],
            word_cost=word_counts[idx],
        )
        for idx in selected_indices
    ]
    breakdown = evaluate_coverage_subset(
        selected_candidates,
        redundancy_weight=redundancy_weight,
        coverage_weight=coverage_weight,
    )

    return CoverageSelectionResult(
        selected_chunks=selected,
        breakdown=breakdown,
        total_words_before=total_words_before,
        runtime_seconds=perf_counter() - started,
    )
