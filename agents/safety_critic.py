"""
Node 3 — Safety & Conflict Critic (Reflection / Self-Critique pattern).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from agents.helpers import safe_json_extract
from agents.llms import DEFAULT_OPENROUTER_MODEL, get_openrouter_llm
from agents.state import KNOWN_CONFLICTS, AgentState

logger = logging.getLogger("beauty_agents")

CRITIC_SYSTEM = """You are the Safety & Conflict Critic for Beauty AI.

DESIGN PATTERN: Reflection / Self-Critique
Check the draft for:
1. Ingredient conflicts (e.g. {conflicts})
2. Risks for the stated skin type
3. Missing SPF / patch-test / dermatologist caveats when needed

Respond with ONLY compact JSON (no markdown fences):
{{
  "risk_level": "low" | "medium" | "high",
  "issues_found": ["short bullet"],
  "refined_answer": "<concise user-facing answer with safety fixes>",
  "critique_summary": "<1-2 sentences>"
}}

refined_answer rules: keep useful advice, qualify risky combos, speak to the user directly, stay under ~180 words.
""".format(conflicts="; ".join(KNOWN_CONFLICTS[:3]))


def safety_critic_node(
    state: AgentState,
    openrouter_api_key: Optional[str] = None,
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL,
) -> dict:
    """
    DESIGN PATTERN: Reflection / Self-Critique
    A second LLM pass inspects Agent 2's draft for ingredient conflicts
    and skin-type risks, then emits a refined final answer.
    """
    trace: dict[str, Any] = {
        "agent": "Safety & Conflict Critic",
        "pattern": "Reflection / Self-Critique",
        "model": openrouter_model,
        "status": "ok",
    }

    draft = state.get("rag_response") or ""
    if not draft.strip():
        msg = (
            "I could not generate a grounded answer from the knowledge base. "
            "Please try rephrasing your question, or consult a dermatologist "
            "for personalised medical advice."
        )
        trace["thought"] = "Empty draft from Expert Advisor."
        trace["output"] = "risk_level=high (empty)"
        return {
            "safety_critique": "Empty upstream response.",
            "risk_level": "high",
            "final_answer": msg,
            "agent_trace": [trace],
        }

    try:
        llm = get_openrouter_llm(
            api_key=openrouter_api_key,
            model=openrouter_model,
            temperature=0.1,
            max_tokens=800,
        )
        messages = [
            SystemMessage(content=CRITIC_SYSTEM),
            HumanMessage(
                content=(
                    f"User query: {state['query']}\n"
                    f"Skin type: {state.get('skin_type') or 'not specified'}\n"
                    f"Intent category: {state.get('category')}\n\n"
                    f"--- Expert Advisor draft ---\n{draft}"
                )
            ),
        ]
        raw = llm.invoke(messages).content
        parsed = safe_json_extract(raw)

        refined = parsed.get("refined_answer") or draft
        critique = parsed.get("critique_summary") or "No major issues noted."
        risk = parsed.get("risk_level", "low")
        issues = parsed.get("issues_found") or []

        trace["thought"] = critique
        trace["risk_level"] = risk
        trace["issues_found"] = issues
        trace["output"] = f"risk={risk}; issues={len(issues)}"

        logger.info("Safety Critic risk=%s issues=%d", risk, len(issues))

        return {
            "safety_critique": critique,
            "risk_level": risk if risk in ("low", "medium", "high") else "low",
            "final_answer": refined,
            "agent_trace": [trace],
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("Safety Critic failed — returning draft with disclaimer")
        disclaimer = (
            "\n\n---\n⚠️ Safety note: The automated safety reviewer was unavailable. "
            "Avoid combining strong actives (e.g. Retinol with AHA/BHA) without "
            "professional guidance. Patch-test new products. This is not medical advice."
        )
        trace["status"] = "error"
        trace["thought"] = str(exc)
        trace["output"] = "fallback disclaimer appended"
        return {
            "safety_critique": f"Critic error: {exc}",
            "risk_level": "medium",
            "final_answer": draft + disclaimer,
            "agent_trace": [trace],
            "error": state.get("error", "") + f" | Critic error: {exc}",
        }
