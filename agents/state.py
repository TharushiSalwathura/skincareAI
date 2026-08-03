"""
Shared LangGraph state and constants for the Beauty AI workflow.
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

PERSIST_DIR = Path("./chroma_db")
COLLECTION_NAME = "beauty_skincare_kb"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

IntentCategory = Literal[
    "Product Recommendation",
    "Ingredient Analysis",
    "General Skincare FAQ",
]

VALID_CATEGORIES: set[str] = {
    "Product Recommendation",
    "Ingredient Analysis",
    "General Skincare FAQ",
}

# Known high-risk ingredient conflict pairs (used to bias the critic prompt)
KNOWN_CONFLICTS = [
    "Retinol / Retinoids + AHA (glycolic, lactic) or BHA (salicylic acid)",
    "Vitamin C (L-ascorbic acid) + Niacinamide in high concentrations (context-dependent)",
    "Benzoyl Peroxide + Retinol (oxidation / irritation)",
    "Multiple strong actives stacked on sensitive / barrier-impaired skin",
]


class AgentState(TypedDict):
    """
    Shared state passed between LangGraph nodes.
    `agent_trace` accumulates structured thoughts for the Streamlit UI
    (viva-friendly observability of each design pattern).
    """

    query: str
    skin_type: str
    category: str
    rag_response: str
    safety_critique: str
    risk_level: str  # "low" | "medium" | "high"
    final_answer: str
    # Append-only list of trace dicts for UI rendering
    agent_trace: Annotated[list[dict[str, Any]], operator.add]
    error: str
