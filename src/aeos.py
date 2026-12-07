"""Simple, deterministic AEOS v1 context selection."""

from dataclasses import dataclass

import numpy as np

from .vector_store import SearchResult


@dataclass(frozen=True)
class ChunkDiagnostic:
    """Explain one chunk's AEOS selection decision."""

    result: SearchResult
    relevance: float
    redundancy: float
    redundancy_penalty: float
    utility: float
    word_count: int
    selected: bool
    reason: str


@dataclass(frozen=True)
class SelectionResult:
    """Selected chunks together with their selection diagnostics."""

    selected_chunks: list[SearchResult]
    diagnostics: list[ChunkDiagnostic]
    total_words_before: int
    total_words_after: int


def select_chunks(
    query: str,
    retrieved_chunks: list[SearchResult],
    chunk_embeddings: np.ndarray,
    max_words: int,
    redundancy_weight: float = 0.25,
) -> SelectionResult:
    """Greedily select relevant, non-redundant chunks within a word budget.

    The supplied embeddings must correspond to retrieved_chunks in the same order.
    Embeddings are normalized before comparison, so their dot product is cosine
    similarity. At each iteration, the feasible candidate with the highest
    positive marginal gain in the set objective is selected:
    utility = relevance - (redundancy_weight * sum_positive_similarities).
    """
    if not query.strip():
        raise ValueError("Query cannot be empty")
    if len(retrieved_chunks) != len(chunk_embeddings):
        raise ValueError("Each retrieved chunk must have one embedding")
    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")
    if redundancy_weight < 0:
        raise ValueError("redundancy_weight cannot be negative")
    if not retrieved_chunks:
        return SelectionResult([], [], 0, 0)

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
    selected_embeddings: list[np.ndarray] = []
    diagnostics: list[ChunkDiagnostic | None] = [None] * len(retrieved_chunks)
    remaining = list(range(len(retrieved_chunks)))
    words_used = 0

    def _marginal_metrics(index: int) -> tuple[float, float, float]:
        embedding = normalized[index]
        redundancy = sum(
            max(0.0, float(np.dot(embedding, chosen)))
            for chosen in selected_embeddings
        )
        penalty = redundancy_weight * redundancy
        utility = retrieved_chunks[index].score - penalty
        return redundancy, penalty, utility

    while remaining:
        best_index: int | None = None
        best_metrics: tuple[float, float, float] | None = None
        next_remaining: list[int] = []

        for index in remaining:
            metrics = _marginal_metrics(index)
            redundancy, penalty, utility = metrics
            if words_used + word_counts[index] > max_words:
                diagnostics[index] = ChunkDiagnostic(
                    result=retrieved_chunks[index],
                    relevance=retrieved_chunks[index].score,
                    redundancy=redundancy,
                    redundancy_penalty=penalty,
                    utility=utility,
                    word_count=word_counts[index],
                    selected=False,
                    reason="rejected_word_budget",
                )
                continue
            if utility <= 0:
                diagnostics[index] = ChunkDiagnostic(
                    result=retrieved_chunks[index],
                    relevance=retrieved_chunks[index].score,
                    redundancy=redundancy,
                    redundancy_penalty=penalty,
                    utility=utility,
                    word_count=word_counts[index],
                    selected=False,
                    reason="rejected_non_positive_utility",
                )
                continue

            next_remaining.append(index)
            if best_metrics is None or utility > best_metrics[2] + 1e-9:
                best_index = index
                best_metrics = metrics

        if best_index is None or best_metrics is None:
            break

        redundancy, penalty, utility = best_metrics
        result = retrieved_chunks[best_index]
        selected.append(result)
        selected_embeddings.append(normalized[best_index])
        words_used += word_counts[best_index]
        remaining = [index for index in next_remaining if index != best_index]

        diagnostics[best_index] = ChunkDiagnostic(
            result=result,
            relevance=result.score,
            redundancy=redundancy,
            redundancy_penalty=penalty,
            utility=utility,
            word_count=word_counts[best_index],
            selected=True,
            reason="selected",
        )

    final_diagnostics = [item for item in diagnostics if item is not None]
    return SelectionResult(selected, final_diagnostics, total_words_before, words_used)


def standard_rag_selection(retrieved_chunks: list[SearchResult]) -> SelectionResult:
    """Return diagnostics for standard RAG, which sends all retrieved chunks."""
    diagnostics = [
        ChunkDiagnostic(
            result=item,
            relevance=item.score,
            redundancy=0.0,
            redundancy_penalty=0.0,
            utility=item.score,
            word_count=len(item.chunk.text.split()),
            selected=True,
            reason="selected_standard_rag",
        )
        for item in retrieved_chunks
    ]
    total_words = sum(item.word_count for item in diagnostics)
    return SelectionResult(list(retrieved_chunks), diagnostics, total_words, total_words)


def budget_matched_selection(
    retrieved_chunks: list[SearchResult], max_words: int
) -> SelectionResult:
    """Select retrieved chunks in rank order, stopping when word budget is reached."""
    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")

    selected: list[SearchResult] = []
    diagnostics: list[ChunkDiagnostic] = []
    words_used = 0
    total_words_before = sum(len(item.chunk.text.split()) for item in retrieved_chunks)
    stopped = False

    for item in retrieved_chunks:
        word_count = len(item.chunk.text.split())
        if not stopped and words_used + word_count <= max_words:
            selected.append(item)
            words_used += word_count
            selected_status, reason = True, "selected_budget_matched"
        else:
            stopped = True
            selected_status, reason = False, "rejected_word_budget"

        diagnostics.append(
            ChunkDiagnostic(
                result=item,
                relevance=item.score,
                redundancy=0.0,
                redundancy_penalty=0.0,
                utility=item.score,
                word_count=word_count,
                selected=selected_status,
                reason=reason,
            )
        )

    return SelectionResult(selected, diagnostics, total_words_before, words_used)
