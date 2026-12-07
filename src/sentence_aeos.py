"""Sentence-level AEOS candidate construction and selection preserving provenance."""

from dataclasses import dataclass
import re
from time import perf_counter

import numpy as np

from .aeos import select_chunks
from .chunking import Chunk
from .exact_optimizer import candidates_from_results, evaluate_subset
from .vector_store import SearchResult

_SENTENCE_ABBREVIATIONS = frozenset({
    "jr", "sr", "dr", "mr", "mrs", "ms", "prof", "rev", "st", "mt",
    "gen", "col", "lt", "capt", "sgt", "maj", "pres", "gov", "sen", "rep", "hon",
    "inc", "co", "ltd", "corp", "no", "vol", "vs", "etc", "approx", "ca", "est",
    "e.g", "i.e", "fig", "eq", "pp", "al", "cf",
    "jan", "feb", "mar", "apr", "aug", "sep", "sept", "oct", "nov", "dec",
    "u.s", "u.k", "u.s.a", "a.m", "p.m", "ph.d", "a.d", "b.c",
})


def split_paragraph_sentences(text: str) -> list[str]:
    """Split paragraph text into sentences without breaking at abbreviations or initials."""
    text = text.strip()
    if not text:
        return []

    sentences: list[str] = []
    start = 0
    for match in re.finditer(r"([.!?])([\"'\)\]\u201d]*)\s+", text):
        punct = match.group(1)
        end_punct = match.end(1)
        split_at = match.end()
        if punct == ".":
            prefix = text[start:end_punct]
            last_word = prefix.rsplit(None, 1)[-1] if prefix.strip() else ""
            stem = last_word.lstrip("(\"'[\u201c").rstrip(".").lower()
            if stem:
                if stem in _SENTENCE_ABBREVIATIONS:
                    continue
                if len(stem) == 1 and stem.isalpha():
                    continue
                if "." in stem and all(
                    len(part) == 1 and part.isalpha() for part in stem.split(".")
                ):
                    continue
                next_char = text[split_at] if split_at < len(text) else ""
                if next_char.islower():
                    continue

        sentence = text[start : match.end(2)].strip()
        if sentence:
            sentences.append(sentence)
        start = split_at

    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


@dataclass(frozen=True)
class SentenceCandidate:
    """A sentence-level retrieval candidate with original paragraph provenance."""

    text: str
    source: str
    sent_idx: int
    relevance: float
    embedding: np.ndarray
    word_count: int


@dataclass(frozen=True)
class SentenceSelectionResult:
    """Selected sentences with provenance, AEOS utility, and diagnostics."""

    selected_sentences: list[SentenceCandidate]
    utility: float
    relevance_contribution: float
    redundancy_penalty: float
    total_words_before: int
    total_words_after: int
    candidate_count: int
    runtime_seconds: float


def build_sentence_candidates(
    query_embedding: np.ndarray,
    retrieved_chunks: list[SearchResult],
    embedder,
    paragraphs_by_title: dict[str, str] | None = None,
) -> list[SentenceCandidate]:
    """Build scored sentence candidates from retrieved paragraphs preserving (source, sent_idx).

    Only paragraphs whose `source` titles appear in `retrieved_chunks` are expanded.
    When `paragraphs_by_title` is unavailable, falls back to splitting retrieved chunks.
    """
    if not retrieved_chunks:
        return []

    q_vec = np.asarray(query_embedding, dtype="float32").reshape(-1)
    q_norm = float(np.linalg.norm(q_vec))
    if q_norm == 0.0:
        raise ValueError("query_embedding cannot be a zero vector")
    q_unit = q_vec / q_norm

    raw_items: list[tuple[str, int, str]] = []
    seen_sources: list[str] = []
    for item in retrieved_chunks:
        if item.chunk.source not in seen_sources:
            seen_sources.append(item.chunk.source)

    if paragraphs_by_title:
        for source in seen_sources:
            para_text = paragraphs_by_title.get(source)
            if para_text is None:
                continue
            for sent_idx, sent_text in enumerate(split_paragraph_sentences(para_text)):
                if sent_text:
                    raw_items.append((source, sent_idx, sent_text))

    if not raw_items:
        # Fallback when full paragraph texts are not supplied.
        seen_chunk_sents: set[tuple[str, str]] = set()
        per_source_counter: dict[str, int] = {}
        for item in retrieved_chunks:
            src = item.chunk.source
            for sent_text in split_paragraph_sentences(item.chunk.text):
                if sent_text and (src, sent_text) not in seen_chunk_sents:
                    seen_chunk_sents.add((src, sent_text))
                    idx = per_source_counter.get(src, 0)
                    per_source_counter[src] = idx + 1
                    raw_items.append((src, idx, sent_text))

    if not raw_items:
        return []

    embeddings = embedder.encode([text for _, _, text in raw_items]).astype("float32")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Sentence embeddings cannot contain zero vectors")
    normalized = embeddings / norms

    candidates: list[SentenceCandidate] = []
    for (source, sent_idx, text), emb in zip(raw_items, normalized):
        relevance = float(np.dot(q_unit, emb))
        candidates.append(
            SentenceCandidate(
                text=text,
                source=source,
                sent_idx=sent_idx,
                relevance=relevance,
                embedding=emb,
                word_count=len(text.split()),
            )
        )

    candidates.sort(key=lambda c: (-c.relevance, c.source, c.sent_idx))
    return candidates


def select_sentence_aeos(
    query: str,
    sentence_candidates: list[SentenceCandidate],
    max_words: int,
    redundancy_weight: float = 0.25,
) -> SentenceSelectionResult:
    """Select sentence-level candidates under the exact AEOS greedy objective and word budget."""
    if not query.strip():
        raise ValueError("Query cannot be empty")
    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")
    if redundancy_weight < 0:
        raise ValueError("redundancy_weight cannot be negative")

    started = perf_counter()
    if not sentence_candidates:
        return SentenceSelectionResult(
            selected_sentences=[],
            utility=0.0,
            relevance_contribution=0.0,
            redundancy_penalty=0.0,
            total_words_before=0,
            total_words_after=0,
            candidate_count=0,
            runtime_seconds=perf_counter() - started,
        )

    search_results = [
        SearchResult(Chunk(cand.text, cand.source, idx + 1), cand.relevance)
        for idx, cand in enumerate(sentence_candidates)
    ]
    embeddings = np.stack([cand.embedding for cand in sentence_candidates]).astype("float32")

    selection = select_chunks(
        query,
        search_results,
        embeddings,
        max_words=max_words,
        redundancy_weight=redundancy_weight,
    )
    selected_indices = {res.chunk.number - 1 for res in selection.selected_chunks}
    selected_sentences = [
        sentence_candidates[res.chunk.number - 1] for res in selection.selected_chunks
    ]

    exact_candidates = candidates_from_results(search_results, embeddings)
    selected_exact_cands = [
        cand for idx, cand in enumerate(exact_candidates) if idx in selected_indices
    ]
    breakdown = evaluate_subset(selected_exact_cands, redundancy_weight)

    return SentenceSelectionResult(
        selected_sentences=selected_sentences,
        utility=breakdown.utility,
        relevance_contribution=breakdown.relevance_contribution,
        redundancy_penalty=breakdown.redundancy_penalty,
        total_words_before=selection.total_words_before,
        total_words_after=selection.total_words_after,
        candidate_count=len(sentence_candidates),
        runtime_seconds=perf_counter() - started,
    )
