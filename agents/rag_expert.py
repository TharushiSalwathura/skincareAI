"""
Node 2 — RAG & Expert Advisor (ReAct / Tool-Use pattern).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from agents.helpers import last_ai_text
from agents.llms import DEFAULT_OPENROUTER_MODEL, get_openrouter_llm
from agents.retrieval import (
    get_vectorstore,
    query_skincare_knowledge_base,
    search_knowledge_base,
)
from agents.state import AgentState

logger = logging.getLogger("beauty_agents")


def _expert_system_prompt(category: str, skin_type: str) -> str:
    skin = skin_type or "not specified"
    return f"""You are a skincare Expert Advisor for Beauty AI.

Intent category: {category}
Skin type: {skin}

DESIGN PATTERN: ReAct / Tool-Use (one retrieve → reason → answer cycle)
- Ground claims in the retrieved documentation below.
- Cite source document names when possible.
- Keep the answer concise (short paragraphs / bullets). Aim under ~180 words.
- Match style to intent: Product Recommendation | Ingredient Analysis | FAQ.
- Never diagnose medical conditions. Warn on conflicting actives.
"""


def rag_expert_node(
    state: AgentState,
    openrouter_api_key: Optional[str] = None,
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL,
    use_full_react: bool = False,
) -> dict:
    """
    DESIGN PATTERN: ReAct / Tool-Use

    Default (fast): one Tool-Use cycle —
      Act: call `query_skincare_knowledge_base`
      Observe: retrieved chunks
      Reason/Answer: single OpenRouter completion

    Optional `use_full_react=True`: multi-turn LangGraph ReAct agent
    (slower — several LLM round-trips).
    """
    trace: dict[str, Any] = {
        "agent": "RAG & Expert Advisor",
        "pattern": "ReAct / Tool-Use",
        "model": openrouter_model,
        "status": "ok",
        "tools_used": [],
    }

    category = state.get("category") or "General Skincare FAQ"
    skin_type = state.get("skin_type") or "not specified"
    query = state["query"]

    try:
        get_vectorstore()

        if use_full_react:
            final_text, trace = _rag_full_react(
                query, category, skin_type, openrouter_api_key, openrouter_model, trace
            )
        else:
            # --- Fast single Tool-Use cycle (default) ---
            tool_args = {"search_query": query}
            context = query_skincare_knowledge_base.invoke(tool_args)
            trace["tools_used"].append(
                {"name": "query_skincare_knowledge_base", "args": tool_args}
            )
            trace["retrieval_preview"] = str(context)[:600]
            trace["thought"] = (
                f"Tool-Use cycle: retrieved KB for '{category}', "
                "then synthesised answer in one LLM call."
            )

            llm = get_openrouter_llm(
                api_key=openrouter_api_key,
                model=openrouter_model,
                temperature=0.3,
                max_tokens=700,
            )
            messages = [
                SystemMessage(content=_expert_system_prompt(category, skin_type)),
                HumanMessage(
                    content=(
                        f"Tool observation (knowledge base):\n{context}\n\n"
                        f"User question: {query}\n\n"
                        "Write the expert answer now."
                    )
                ),
            ]
            final_text = str(llm.invoke(messages).content)

        trace["output"] = final_text[:500] + ("…" if len(final_text) > 500 else "")
        logger.info("RAG Expert produced %d chars", len(final_text))

        return {
            "rag_response": final_text,
            "agent_trace": [trace],
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("RAG Expert node failed")
        fallback = _fallback_rag_answer(
            query, category, skin_type, openrouter_api_key, openrouter_model
        )
        trace["status"] = "degraded"
        trace["thought"] = f"Expert failed ({exc}); used retrieval+LLM fallback."
        trace["output"] = fallback[:500]
        return {
            "rag_response": fallback,
            "agent_trace": [trace],
            "error": state.get("error", "") + f" | RAG soft-fail: {exc}",
        }


def _rag_full_react(
    query: str,
    category: str,
    skin_type: str,
    openrouter_api_key: Optional[str],
    openrouter_model: str,
    trace: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Multi-turn ReAct loop — slower; kept for viva demos."""
    llm = get_openrouter_llm(
        api_key=openrouter_api_key,
        model=openrouter_model,
        temperature=0.3,
        max_tokens=700,
    )
    system_prompt = _expert_system_prompt(category, skin_type)
    tools = [query_skincare_knowledge_base]
    try:
        react_agent = create_react_agent(llm, tools, prompt=system_prompt)
    except TypeError:
        try:
            react_agent = create_react_agent(llm, tools, state_modifier=system_prompt)
        except TypeError:
            react_agent = create_react_agent(llm, tools)

    result = react_agent.invoke(
        {
            "messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"User question:\n{query}"),
            ]
        },
        config={"recursion_limit": 6},
    )
    messages: list[BaseMessage] = result.get("messages", [])
    tool_snippets: list[str] = []
    for msg in messages:
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                trace["tools_used"].append(
                    {"name": tc.get("name", "tool"), "args": tc.get("args", {})}
                )
        if getattr(msg, "type", "") == "tool":
            tool_snippets.append(str(msg.content)[:600])

    final_text = last_ai_text(messages) or _fallback_rag_answer(
        query, category, skin_type, openrouter_api_key, openrouter_model
    )
    trace["thought"] = (
        f"Full ReAct finished with {len(trace['tools_used'])} tool call(s)."
    )
    if tool_snippets:
        trace["retrieval_preview"] = tool_snippets[0]
    return final_text, trace


def _fallback_rag_answer(
    query: str,
    category: str,
    skin_type: str,
    openrouter_api_key: Optional[str],
    openrouter_model: str,
) -> str:
    """Direct retrieve + one LLM call."""
    context = search_knowledge_base(query, k=3)
    llm = get_openrouter_llm(
        api_key=openrouter_api_key,
        model=openrouter_model,
        temperature=0.3,
        max_tokens=700,
    )
    messages = [
        SystemMessage(content=_expert_system_prompt(category, skin_type)),
        HumanMessage(
            content=(
                f"Retrieved context:\n{context}\n\n"
                f"Answer briefly.\n\nQuestion: {query}"
            )
        ),
    ]
    return str(llm.invoke(messages).content)
