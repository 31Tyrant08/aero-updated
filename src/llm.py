"""Answer generation with a configurable LLM provider."""

from .config import Settings
from .vector_store import SearchResult


class LLMConfigurationError(RuntimeError):
    """Raised when a selected LLM provider is not configured."""


def build_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks for an LLM prompt."""
    return "\n\n".join(
        f"[Source: {item.chunk.source}]\n{item.chunk.text}" for item in results
    )


def build_qa_messages(question: str, context: str) -> list[dict]:
    """Construct a concise QA prompt asking for the direct answer only."""
    return [
        {
            "role": "system",
            "content": (
                "Answer the question concisely using ONLY the provided context. "
                "Give a direct, short answer (e.g., a name, place, entity, date, or yes/no) "
                "without preamble or explanation. If the context is insufficient, answer 'Unknown'."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}\n\nConcise Answer:",
        },
    ]


def generate_answer(question: str, results: list[SearchResult], settings: Settings) -> str:
    """Generate an answer grounded only in retrieved context."""
    context = build_context(results)
    if settings.llm_provider == "extractive":
        if not results:
            return "Baseline answer (from retrieved context):\nNo relevant context was retrieved."
        return f"Baseline answer (from retrieved context):\n{context}"
    if settings.llm_provider != "openai":
        raise LLMConfigurationError(
            "Unsupported AERO_LLM_PROVIDER. Use 'extractive' or 'openai'."
        )
    if not settings.openai_api_key:
        raise LLMConfigurationError(
            "OPENAI_API_KEY is required when AERO_LLM_PROVIDER=openai."
        )

    try:
        from openai import OpenAI

        client_options = {"api_key": settings.openai_api_key}
        if settings.llm_base_url:
            client_options["base_url"] = settings.llm_base_url
        client = OpenAI(**client_options)
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=build_qa_messages(question, context),
            temperature=0,
        )
        return (response.choices[0].message.content or "").strip() or "The LLM returned an empty answer."
    except Exception as error:
        raise RuntimeError(f"LLM request failed: {error}") from error
