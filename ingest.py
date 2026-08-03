"""
ingest.py — RAG Document Ingestion Pipeline
=============================================
Reads beauty/skincare PDFs from ./data, chunks them with
RecursiveCharacterTextSplitter, embeds via HuggingFace
(all-MiniLM-L6-v2), and persists to a local ChromaDB store.

Usage:
    python ingest.py
    python ingest.py --data_dir ./data --persist_dir ./chroma_db --reset
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
DEFAULT_DATA_DIR = Path("./data")
DEFAULT_PERSIST_DIR = Path("./chroma_db")
COLLECTION_NAME = "beauty_skincare_kb"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chunk settings tuned for product ingredient sheets & FAQs
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ingest")


def build_embeddings() -> HuggingFaceEmbeddings:
    """Load the local HuggingFace sentence-transformer embedding model."""
    logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_pdfs(data_dir: Path) -> list:
    """
    Load every PDF under data_dir (non-recursive by default via DirectoryLoader).
    Each page becomes a LangChain Document with source metadata.
    """
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir.resolve()}\n"
            "Create ./data and add 20+ skincare product PDFs, "
            "or run: python generate_sample_data.py"
        )

    pdf_files = list(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {data_dir.resolve()}.\n"
            "Add product documentation PDFs or run: python generate_sample_data.py"
        )

    logger.info("Found %d PDF(s) in %s", len(pdf_files), data_dir)

    loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
        use_multithreading=True,
    )
    documents = loader.load()
    logger.info("Loaded %d page(s) from PDFs", len(documents))
    return documents


def chunk_documents(documents: list) -> list:
    """
    Split documents into overlapping chunks.
    RecursiveCharacterTextSplitter prefers paragraph → sentence → word boundaries,
    which preserves ingredient lists and warning boxes better than fixed-size splits.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(documents)

    # Enrich metadata for better citation in the RAG agent
    for i, chunk in enumerate(chunks):
        source = Path(chunk.metadata.get("source", "unknown")).name
        chunk.metadata["chunk_id"] = i
        chunk.metadata["doc_name"] = source

    logger.info("Created %d text chunk(s)", len(chunks))
    return chunks


def persist_to_chroma(
    chunks: list,
    persist_dir: Path,
    embeddings: HuggingFaceEmbeddings,
    reset: bool = False,
) -> Chroma:
    """Embed chunks and write them to a persistently stored Chroma collection."""
    if reset and persist_dir.exists():
        logger.warning("Reset flag set — removing existing store at %s", persist_dir)
        shutil.rmtree(persist_dir)

    persist_dir.mkdir(parents=True, exist_ok=True)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name=COLLECTION_NAME,
    )
    count = vectorstore._collection.count()  # noqa: SLF001 — intentional diagnostics
    logger.info(
        "ChromaDB ready | collection=%s | vectors=%d | path=%s",
        COLLECTION_NAME,
        count,
        persist_dir.resolve(),
    )
    return vectorstore


def run_ingestion(
    data_dir: Path = DEFAULT_DATA_DIR,
    persist_dir: Path = DEFAULT_PERSIST_DIR,
    reset: bool = False,
) -> None:
    """End-to-end ingestion: load → chunk → embed → persist."""
    logger.info("=" * 60)
    logger.info("Beauty AI — Knowledge Base Ingestion")
    logger.info("=" * 60)

    try:
        documents = load_pdfs(data_dir)
        if len(documents) < 1:
            raise RuntimeError("No document pages extracted from PDFs.")

        chunks = chunk_documents(documents)
        embeddings = build_embeddings()
        persist_to_chroma(chunks, persist_dir, embeddings, reset=reset)

        logger.info("Ingestion completed successfully.")
        logger.info("You can now launch the app:  streamlit run app.py")
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 — top-level CLI guard
        logger.exception("Ingestion failed: %s", exc)
        sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest skincare PDFs into ChromaDB for Beauty AI RAG."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing product PDFs (default: ./data)",
    )
    parser.add_argument(
        "--persist_dir",
        type=Path,
        default=DEFAULT_PERSIST_DIR,
        help="Chroma persistence directory (default: ./chroma_db)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and rebuild the vector store from scratch",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ingestion(
        data_dir=args.data_dir,
        persist_dir=args.persist_dir,
        reset=args.reset,
    )

# Optimized chunk overlap and embedding parameters
