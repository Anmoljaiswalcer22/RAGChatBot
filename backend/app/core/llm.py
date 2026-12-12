"""LLM factory. Swap providers by changing LLM_PROVIDER in .env."""
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel

from app.core.config import get_settings


class LLMConfigError(RuntimeError):
    pass


def _build(model_role: str) -> BaseChatModel:
    s = get_settings()
    provider = s.llm_provider.lower()

    if provider == "groq":
        # 🔌 API INTEGRATION POINT #1: the Groq key from backend/.env is used here
        if not s.groq_api_key:
            raise LLMConfigError("GROQ_API_KEY is not set. Add it to backend/.env or Render env vars.")
        from langchain_groq import ChatGroq

        model = s.groq_model if model_role == "main" else s.groq_grader_model
        extra = {}
        if s.groq_reasoning_effort and "gpt-oss" in model:
            extra["reasoning_effort"] = s.groq_reasoning_effort  # faster replies from reasoning models
        return ChatGroq(api_key=s.groq_api_key, model=model, temperature=s.llm_temperature, **extra)

    if provider == "openai":
        # 🔌 API INTEGRATION POINT #3: the OpenAI key from backend/.env is used here
        if not s.openai_api_key:
            raise LLMConfigError("OPENAI_API_KEY is not set.")
        from langchain_openai import ChatOpenAI

        model = s.openai_model if model_role == "main" else s.openai_grader_model
        return ChatOpenAI(api_key=s.openai_api_key, model=model, temperature=s.llm_temperature)

    raise LLMConfigError(f"Unknown LLM_PROVIDER '{s.llm_provider}'. Use 'groq' or 'openai'.")


@lru_cache
def get_llm() -> BaseChatModel:
    """Strong model used to write answers and rewrite queries."""
    return _build("main")


@lru_cache
def get_grader_llm() -> BaseChatModel:
    """Small, fast model used for yes/no grading decisions."""
    return _build("grader")
