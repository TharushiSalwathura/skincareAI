"""
LLM factory helpers - Groq (router) and OpenRouter (expert + critic).
"""

from __future__ import annotations

import os
from typing import Optional

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

# Fast default - Claude Sonnet is accurate but often 30-90s via OpenRouter.
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"


def _require_key(name: str, value: Optional[str]) -> str:
    if not value:
        raise EnvironmentError(
            f"Missing API key: {name}. "
            "Set it in Streamlit secrets, environment variables, or .env"
        )
    return value


def get_groq_llm(
    api_key: Optional[str] = None,
    model: str = "llama-3.1-8b-instant",
    temperature: float = 0.0,
) -> ChatGroq:
    """Agent 1 - fast, cheap classification on Groq."""
    key = _require_key("GROQ_API_KEY", api_key or os.getenv("GROQ_API_KEY"))
    return ChatGroq(
        groq_api_key=key,
        model_name=model,
        temperature=temperature,
        max_tokens=256,
    )


def get_openrouter_llm(
    api_key: Optional[str] = None,
    model: str = DEFAULT_OPENROUTER_MODEL,
    temperature: float = 0.3,
    max_tokens: int = 900,
) -> ChatOpenAI:
    """
    Agents 2 & 3 - OpenRouter-compatible OpenAI client.
    Default: GPT-4o Mini (fast). Claude 3.5 Sonnet remains selectable in the UI.
    """
    key = _require_key(
        "OPENROUTER_API_KEY", api_key or os.getenv("OPENROUTER_API_KEY")
    )
    return ChatOpenAI(
        api_key=key,
        base_url="https://openrouter.ai/api/v1",
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=45,
        max_retries=1,
        default_headers={
            "HTTP-Referer": "https://beauty-ai-advisor.local",
            "X-Title": "Beauty AI Personalized Skincare Advisor",
        },
    )