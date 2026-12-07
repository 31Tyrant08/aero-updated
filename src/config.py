"""Configuration read from environment variables."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    """Settings for the baseline RAG pipeline."""

    embedding_model: str = os.getenv(
        "AERO_EMBEDDING_MODEL", "all-MiniLM-L6-v2"
    )
    llm_provider: str = os.getenv("AERO_LLM_PROVIDER", "extractive").lower()
    llm_model: str = os.getenv("AERO_LLM_MODEL", "gpt-4o-mini")
    llm_base_url: str | None = os.getenv("AERO_LLM_BASE_URL")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    rag_mode: str = os.getenv("AERO_RAG_MODE", "STANDARD_RAG").upper()
    aeos_max_words: int = int(os.getenv("AERO_AEOS_MAX_WORDS", "120"))
    aeos_redundancy_weight: float = float(
        os.getenv("AERO_AEOS_REDUNDANCY_WEIGHT", "0.25")
    )
