"""
Node 1 — Intent & Category Router (Router / Classification pattern).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from agents.helpers import fuzzy_category, safe_json_extract
from agents.llms import get_groq_llm
from agents.state import VALID_CATEGORIES, AgentState

logger = logging.getLogger("beauty_agents")

ROUTER_SYSTEM = """You are the Intent & Category Router for a skincare advisor.
Classify the user query into EXACTLY one of these categories:

1. "Product Recommendation" — user wants product suggestions, routines, or comparisons.
2. "Ingredient Analysis" — user asks about actives, incompatibilities, percentages, INCI.
3. "General Skincare FAQ" — general advice, skin science, lifestyle, myths, basics.

Respond with ONLY compact JSON (no markdown fences):
{"category": "<one of the three exact strings>", "reasoning": "<one short sentence>"}
"""


def router_node(state: AgentState, groq_api_key: Optional[str] = None) -> dict:
    """
    DESIGN PATTERN: Router / Classification
    Uses a fast Groq Llama model to route the query so downstream agents
    can specialise their prompts without hard-coded keyword rules.
    """
    trace: dict[str, Any] = {
        "agent": "Intent & Category Router",
        "pattern": "Router / Classification",
        "model": "llama-3.1-8b-instant (Groq)",
        "status": "ok",
    }

    try:
        llm = get_groq_llm(api_key=groq_api_key)
        messages = [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(
                content=(
                    f"User query: {state['query']}\n"
                    f"Skin type context: {state.get('skin_type') or 'not specified'}"
                )
            ),
        ]
        raw = llm.invoke(messages).content
        parsed = safe_json_extract(raw)

        category = parsed.get("category", "General Skincare FAQ")
        if category not in VALID_CATEGORIES:
            # Fuzzy fallback if the model drifts slightly
            category = fuzzy_category(category)

        reasoning = parsed.get("reasoning", "Defaulted to FAQ.")
        trace["thought"] = reasoning
        trace["output"] = category
        logger.info("Router → %s (%s)", category, reasoning)

        return {
            "category": category,
            "agent_trace": [trace],
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("Router node failed")
        trace["status"] = "error"
        trace["thought"] = str(exc)
        trace["output"] = "General Skincare FAQ"
        return {
            "category": "General Skincare FAQ",
            "agent_trace": [trace],
            "error": f"Router error (fallback FAQ): {exc}",
        }

# Refined intent router prompt template
