"""System 2 reasoners (LLM backends)."""

from quycheneu.config import Settings
from quycheneu.llm.base import Reasoner
from quycheneu.llm.cloud import GeminiReasoner, GroqReasoner
from quycheneu.llm.extractive import ExtractiveReasoner
from quycheneu.llm.ollama import LLMUnavailableError, OllamaReasoner, ollama_status


def get_reasoner(settings: Settings) -> Reasoner:
    if settings.llm_backend == "ollama":
        return OllamaReasoner(settings.llm_model, settings.ollama_url)
    if settings.llm_backend == "gemini":
        return GeminiReasoner(settings.llm_api_key, settings.llm_model)
    if settings.llm_backend == "groq":
        return GroqReasoner(settings.llm_api_key, settings.llm_model)
    if settings.llm_backend == "extractive":
        return ExtractiveReasoner()
    raise ValueError(
        f"Unknown LLM backend '{settings.llm_backend}' (use 'ollama', 'gemini', 'groq', or 'extractive')."
    )


__all__ = [
    "ExtractiveReasoner",
    "GeminiReasoner",
    "GroqReasoner",
    "LLMUnavailableError",
    "OllamaReasoner",
    "Reasoner",
    "get_reasoner",
    "ollama_status",
]
