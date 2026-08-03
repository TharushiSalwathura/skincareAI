"""
ChromaDB vector store + LangChain retrieval tool shared by the RAG expert.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings

from agents.state import COLLECTION_NAME, EMBEDDING_MODEL, PERSIST_DIR

logger = logging.getLogger("beauty_agents")

_embeddings: Optional[HuggingFaceEmbeddings] = None
_vectorstore: Optional[Chroma] = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_vectorstore(persist_dir: Path = PERSIST_DIR) -> Chroma:
    """Attach to the locally persisted Chroma collection created by ingest.py."""
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    if not persist_dir.exists():
        raise FileNotFoundError(
            f"ChromaDB not found at {persist_dir.resolve()}. "
            "Run `python ingest.py` first (or generate sample PDFs)."
        )

    _vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(persist_dir),
        embedding_function=get_embeddings(),
    )
    return _vectorstore


def search_knowledge_base(query: str, k: int = 3) -> str:
    """
    Low-level retrieval helper used by the @tool wrapper below.
    Returns a formatted string of top-k chunks with source citations.
    k=3 keeps context short so Expert/Critic LLM calls stay fast.
    """
    try:
        store = get_vectorstore()
        docs = store.similarity_search(query, k=k)
        if not docs:
            return "No relevant documents found in the knowledge base."

        parts: list[str] = []
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("doc_name") or Path(
                doc.metadata.get("source", "unknown")
            ).name
            page = doc.metadata.get("page", "?")
            parts.append(
                f"[Source {i}: {source} | page {page}]\n{doc.page_content.strip()}"
            )
        return "\n\n---\n\n".join(parts)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Knowledge base search failed")
        return f"Knowledge base search error: {exc}"


@tool
def query_skincare_knowledge_base(search_query: str) -> str:
    """
    Search the Beauty AI ChromaDB vector store for product docs,
    ingredient sheets, and skincare FAQs. Use this tool whenever you need
    grounded product facts, ingredient info, or routine guidance.

    Args:
        search_query: Natural-language search string (ingredients, concerns, products).
    """
    return search_knowledge_base(search_query, k=3)
