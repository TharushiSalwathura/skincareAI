"""
agents — Multi-Agent LangGraph Workflow for Beauty AI
=====================================================
Package layout:

  state.py          Shared AgentState + constants
  llms.py           Groq / OpenRouter LLM factories
  helpers.py        JSON / message helpers
  retrieval.py      ChromaDB vector store + retrieval tool
  router.py         Agent 1 — Intent & Category Router
  rag_expert.py     Agent 2 — RAG & Expert Advisor
  safety_critic.py  Agent 3 — Safety & Conflict Critic
  graph.py          StateGraph wiring + run_beauty_pipeline

Graph topology:
    START → router → rag_expert → safety_critic → END
"""

from __future__ import annotations

import logging

from agents.graph import build_beauty_graph, run_beauty_pipeline
from agents.llms import DEFAULT_OPENROUTER_MODEL, get_groq_llm, get_openrouter_llm
from agents.rag_expert import rag_expert_node
from agents.retrieval import get_vectorstore, query_skincare_knowledge_base
from agents.router import router_node
from agents.safety_critic import safety_critic_node
from agents.state import AgentState

logger = logging.getLogger("beauty_agents")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

__all__ = [
    "AgentState",
    "DEFAULT_OPENROUTER_MODEL",
    "build_beauty_graph",
    "get_groq_llm",
    "get_openrouter_llm",
    "get_vectorstore",
    "query_skincare_knowledge_base",
    "rag_expert_node",
    "router_node",
    "run_beauty_pipeline",
    "safety_critic_node",
]
