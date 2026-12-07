"""Polynomial-time search optimizers (Beam Search and Swap Search) for AEOS."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .aeos import select_chunks
from .exact_optimizer import CandidateChunk, UtilityBreakdown, evaluate_subset


@dataclass(frozen=True)
class SearchOptimizerResult:
    """Selected candidates, exact utility breakdown, and search diagnostics."""

    selected_candidates: list[CandidateChunk]
    breakdown: UtilityBreakdown
    diagnostics: dict


def _prepare_candidates(
    candidates: list[CandidateChunk], max_words: int, redundancy_weight: float
) -> tuple[list[int], list[float], np.ndarray]:
    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")
    if redundancy_weight < 0:
        raise ValueError("redundancy_weight cannot be negative")
    if not candidates:
        return [], [], np.empty((0, 0), dtype="float64")

    embeddings = np.stack([candidate.embedding for candidate in candidates]).astype("float32")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Candidate embeddings cannot contain zero vectors")
    normalized = embeddings / norms
    sim_matrix = np.clip(normalized @ normalized.T, 0.0, None).astype("float64")
    word_costs = [candidate.word_cost for candidate in candidates]
    relevances = [float(candidate.relevance) for candidate in candidates]
    return word_costs, relevances, sim_matrix


def _subset_from_mask(candidates: list[CandidateChunk], mask: int) -> list[CandidateChunk]:
    return [candidate for idx, candidate in enumerate(candidates) if mask & (1 << idx)]


def beam_search_aeos(
    candidates: list[CandidateChunk],
    max_words: int,
    redundancy_weight: float = 0.25,
    beam_width: int = 4,
) -> SearchOptimizerResult:
    """Beam search over feasible subsets under the exact AEOS objective.

    Maintains up to `beam_width` highest-utility feasible states at each expansion
    depth using deterministic bitmask tie-breaking.
    """
    if beam_width <= 0:
        raise ValueError("beam_width must be greater than zero")

    started = perf_counter()
    word_costs, relevances, sim_matrix = _prepare_candidates(
        candidates, max_words, redundancy_weight
    )

    if not candidates:
        breakdown = evaluate_subset([], redundancy_weight)
        return SearchOptimizerResult(
            selected_candidates=[],
            breakdown=breakdown,
            diagnostics={
                "method": "BEAM_AEOS",
                "beam_width": beam_width,
                "states_evaluated": 1,
                "depth_reached": 0,
                "runtime_seconds": perf_counter() - started,
            },
        )

    num_candidates = len(candidates)
    # State tuple: (bitmask, utility, total_words)
    beam: list[tuple[int, float, int]] = [(0, 0.0, 0)]
    best_mask = 0
    best_util = 0.0
    states_evaluated = 1
    depth_reached = 0

    for depth in range(1, num_candidates + 1):
        next_states: dict[int, tuple[float, int]] = {}
        for mask, util, words in beam:
            for idx in range(num_candidates):
                if mask & (1 << idx):
                    continue
                new_words = words + word_costs[idx]
                if new_words > max_words:
                    continue

                pairwise_sim = sum(
                    float(sim_matrix[idx, chosen])
                    for chosen in range(num_candidates)
                    if mask & (1 << chosen)
                )
                marginal_gain = relevances[idx] - redundancy_weight * pairwise_sim
                if marginal_gain <= 1e-9:
                    continue

                new_mask = mask | (1 << idx)
                new_util = util + marginal_gain
                states_evaluated += 1

                if new_mask not in next_states:
                    next_states[new_mask] = (new_util, new_words)

                if new_util > best_util + 1e-9 or (
                    abs(new_util - best_util) <= 1e-9 and new_mask < best_mask
                ):
                    best_mask = new_mask
                    best_util = new_util

        if not next_states:
            break

        depth_reached = depth
        sorted_states = sorted(
            ((m, u, w) for m, (u, w) in next_states.items()),
            key=lambda item: (-item[1], item[0]),
        )
        beam = sorted_states[:beam_width]

    selected = _subset_from_mask(candidates, best_mask)
    breakdown = evaluate_subset(selected, redundancy_weight)
    runtime = perf_counter() - started
    return SearchOptimizerResult(
        selected_candidates=selected,
        breakdown=breakdown,
        diagnostics={
            "method": "BEAM_AEOS",
            "beam_width": beam_width,
            "states_evaluated": states_evaluated,
            "depth_reached": depth_reached,
            "runtime_seconds": runtime,
        },
    )


def swap_search_aeos(
    candidates: list[CandidateChunk],
    max_words: int,
    redundancy_weight: float = 0.25,
) -> SearchOptimizerResult:
    """Initialize from Greedy AEOS, then apply improving 1-for-1 swaps until convergence."""
    started = perf_counter()
    word_costs, relevances, sim_matrix = _prepare_candidates(
        candidates, max_words, redundancy_weight
    )

    if not candidates:
        breakdown = evaluate_subset([], redundancy_weight)
        return SearchOptimizerResult(
            selected_candidates=[],
            breakdown=breakdown,
            diagnostics={
                "method": "SWAP_AEOS",
                "initial_utility": 0.0,
                "swaps_performed": 0,
                "candidates_evaluated": 0,
                "converged": True,
                "runtime_seconds": perf_counter() - started,
            },
        )

    results = [candidate.result for candidate in candidates]
    embeddings = np.stack([candidate.embedding for candidate in candidates]).astype("float32")
    greedy = select_chunks(
        "__swap_init__",
        results,
        embeddings,
        max_words=max_words,
        redundancy_weight=redundancy_weight,
    )
    selected_ids = {id(res) for res in greedy.selected_chunks}
    selected_set = {
        idx
        for idx, candidate in enumerate(candidates)
        if id(candidate.result) in selected_ids
    }

    def _mask_utility(indices: set[int]) -> float:
        idx_list = sorted(indices)
        rel = sum(relevances[i] for i in idx_list)
        pen = 0.0
        for pos, i in enumerate(idx_list):
            for j in idx_list[pos + 1 :]:
                pen += float(sim_matrix[i, j])
        return rel - redundancy_weight * pen

    current_words = sum(word_costs[i] for i in selected_set)
    current_util = _mask_utility(selected_set)
    initial_util = current_util
    swaps_performed = 0
    candidates_evaluated = 0
    num_candidates = len(candidates)

    while True:
        best_swap: tuple[int, int] | None = None
        best_delta = 0.0
        best_new_mask = 0
        current_mask = sum(1 << i for i in selected_set)

        for out_idx in sorted(selected_set):
            for in_idx in range(num_candidates):
                if in_idx in selected_set:
                    continue
                new_words = current_words - word_costs[out_idx] + word_costs[in_idx]
                if new_words > max_words:
                    continue

                candidates_evaluated += 1
                # Compute exact utility change of replacing out_idx with in_idx
                out_sim = sum(
                    float(sim_matrix[out_idx, j]) for j in selected_set if j != out_idx
                )
                in_sim = sum(
                    float(sim_matrix[in_idx, j]) for j in selected_set if j != out_idx
                )
                delta = (relevances[in_idx] - redundancy_weight * in_sim) - (
                    relevances[out_idx] - redundancy_weight * out_sim
                )
                if delta <= 1e-9:
                    continue

                new_mask = (current_mask & ~(1 << out_idx)) | (1 << in_idx)
                if (
                    best_swap is None
                    or delta > best_delta + 1e-9
                    or (abs(delta - best_delta) <= 1e-9 and new_mask < best_new_mask)
                ):
                    best_swap = (out_idx, in_idx)
                    best_delta = delta
                    best_new_mask = new_mask

        if best_swap is None:
            break

        out_idx, in_idx = best_swap
        selected_set.remove(out_idx)
        selected_set.add(in_idx)
        current_words = current_words - word_costs[out_idx] + word_costs[in_idx]
        current_util = _mask_utility(selected_set)
        swaps_performed += 1

    selected = [candidates[idx] for idx in sorted(selected_set)]
    breakdown = evaluate_subset(selected, redundancy_weight)
    runtime = perf_counter() - started
    return SearchOptimizerResult(
        selected_candidates=selected,
        breakdown=breakdown,
        diagnostics={
            "method": "SWAP_AEOS",
            "initial_utility": float(initial_util),
            "swaps_performed": swaps_performed,
            "candidates_evaluated": candidates_evaluated,
            "converged": True,
            "runtime_seconds": runtime,
        },
    )
