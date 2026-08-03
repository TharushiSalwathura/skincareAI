"""
Shared parsing / message helpers used by agent nodes.
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, BaseMessage


def safe_json_extract(text: str) -> dict:
    """Parse JSON from an LLM response that may include fences or prose."""
    if not text:
        return {}
    cleaned = text.strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to locate the first {...} object
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}
        return {}


def fuzzy_category(raw: str) -> str:
    lowered = (raw or "").lower()
    if "product" in lowered or "recommend" in lowered:
        return "Product Recommendation"
    if "ingredient" in lowered or "active" in lowered or "analysis" in lowered:
        return "Ingredient Analysis"
    return "General Skincare FAQ"


def last_ai_text(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
            content = msg.content
            if isinstance(content, list):
                # Some providers return content blocks
                parts = [
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                ]
                text = "\n".join(p for p in parts if p).strip()
            else:
                text = str(content).strip()
            # Skip intermediate tool-call-only AI messages
            if text:
                return text
    return ""
