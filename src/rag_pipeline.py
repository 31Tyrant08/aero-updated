"""Shared retrieval pipeline with standard and AEOS context-selection modes."""

from dataclasses import dataclass
from pathlib import Path

from .aeos import (
    ChunkDiagnostic,
    budget_matched_selection,
    select_chunks,
    standard_rag_selection,
)
from .chunking import Chunk, split_documents
from .config import Settings
from .document_loader import load_documents
from .embeddings import Embedder
from .exact_optimizer import candidates_from_results, optimize_exact
from .llm import generate_answer
from .vector_store import SearchResult, VectorStore

VALID_MODES = frozenset(
    {"STANDARD_RAG", "BUDGET_MATCHED", "GREEDY_AEOS", "EXACT_AEOS", "AERO_AEOS"}
)


@dataclass(frozen=True)
class PipelineResult:
    """Complete, comparable result for one AERO query run."""

    query: str
    retrieved_chunks: list[SearchResult]
    selected_chunks: list[SearchResult]
    retrieval_scores: list[float]
    aeos_diagnostics: list[ChunkDiagnostic] | None
    input_word_count: int
    selected_word_count: int
    reduction_percentage: float
    answer: str
    mode: str


class RAGPipeline:
    """Documents -> chunks -> embeddings -> FAISS -> selection -> answer."""

    def __init__(self, data_directory: Path, settings: Settings) -> None:
        self.settings = settings
        documents = load_documents(data_directory)
        self.chunks: list[Chunk] = split_documents(documents)
        self.embedder = Embedder(settings.embedding_model)
        chunk_embeddings = self.embedder.encode([chunk.text for chunk in self.chunks])
        self.store = VectorStore(chunk_embeddings, self.chunks)

    def _normalize_mode(self, mode: str | None) -> str:
        selected_mode = (mode or self.settings.rag_mode).upper()
        if selected_mode not in VALID_MODES:
            raise ValueError(
                "mode must be one of STANDARD_RAG, BUDGET_MATCHED, GREEDY_AEOS, EXACT_AEOS, or AERO_AEOS"
            )
        return selected_mode

    def _candidate_embeddings(self, retrieved: list[SearchResult]):
        if hasattr(self.store, "get_embeddings"):
            return self.store.get_embeddings(retrieved)
        return self.embedder.encode([item.chunk.text for item in retrieved])

    def retrieve(self, question: str, top_k: int) -> list[SearchResult]:
        """Retrieve shared Top-K candidates for a question."""
        if not question.strip():
            raise ValueError("Question cannot be empty")
        query_embedding = self.embedder.encode([question])
        return self.store.search(query_embedding, top_k)

    def select(
        self,
        question: str,
        retrieved: list[SearchResult],
        mode: str | None = None,
    ) -> tuple[list[SearchResult], list[ChunkDiagnostic] | None]:
        """Apply the configured context-selection method to retrieved candidates."""
        selected_mode = self._normalize_mode(mode)
        if not retrieved:
            diagnostics = (
                []
                if selected_mode in {"BUDGET_MATCHED", "GREEDY_AEOS", "AERO_AEOS"}
                else None
            )
            return [], diagnostics

        if selected_mode == "STANDARD_RAG":
            selection = standard_rag_selection(retrieved)
            return selection.selected_chunks, None

        if selected_mode == "BUDGET_MATCHED":
            selection = budget_matched_selection(retrieved, self.settings.aeos_max_words)
            return selection.selected_chunks, selection.diagnostics

        candidate_embeddings = self._candidate_embeddings(retrieved)
        if selected_mode in {"GREEDY_AEOS", "AERO_AEOS"}:
            selection = select_chunks(
                question,
                retrieved,
                candidate_embeddings,
                self.settings.aeos_max_words,
                self.settings.aeos_redundancy_weight,
            )
            return selection.selected_chunks, selection.diagnostics

        candidates = candidates_from_results(retrieved, candidate_embeddings)
        exact = optimize_exact(
            candidates,
            self.settings.aeos_max_words,
            self.settings.aeos_redundancy_weight,
        )
        return [candidate.result for candidate in exact.selected_candidates], None

    def ask_from_retrieved(
        self,
        question: str,
        retrieved: list[SearchResult],
        mode: str | None = None,
    ) -> PipelineResult:
        """Run selection and answer generation over a pre-retrieved candidate pool."""
        if not question.strip():
            raise ValueError("Question cannot be empty")
        selected_mode = self._normalize_mode(mode)
        input_words = sum(len(item.chunk.text.split()) for item in retrieved)
        selected, diagnostics = self.select(question, retrieved, selected_mode)
        selected_words = sum(len(item.chunk.text.split()) for item in selected)
        reduction = (
            ((input_words - selected_words) / input_words) * 100
            if input_words
            else 0.0
        )
        answer = generate_answer(question, selected, self.settings)
        return PipelineResult(
            query=question,
            retrieved_chunks=retrieved,
            selected_chunks=selected,
            retrieval_scores=[item.score for item in retrieved],
            aeos_diagnostics=diagnostics,
            input_word_count=input_words,
            selected_word_count=selected_words,
            reduction_percentage=reduction,
            answer=answer,
            mode=selected_mode,
        )

    def ask(self, question: str, top_k: int, mode: str | None = None) -> PipelineResult:
        """Run one selection mode over shared Top-K retrieval logic."""
        retrieved = self.retrieve(question, top_k)
        return self.ask_from_retrieved(question, retrieved, mode)
