"""
Document ingestion: load → chunk → embed → persist FAISS index.
"""
import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
# pyrefly: ignore [missing-import]
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import (
    DATA_DIR,
    FAISS_INDEX_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

logger = logging.getLogger(__name__)


def _load_documents(data_dir: Path) -> List[Document]:
    """Load all .txt files from data_dir."""
    docs: List[Document] = []
    txt_files = list(data_dir.glob("*.txt"))

    if not txt_files:
        raise FileNotFoundError(
            f"No .txt files found in {data_dir}. "
            "Please add healthcare documents to the docs/ folder."
        )

    for path in txt_files:
        try:
            loader = TextLoader(str(path), encoding="utf-8")
            loaded = loader.load()
            # Attach a human-readable source name
            for doc in loaded:
                doc.metadata["source"] = path.name
            docs.extend(loaded)
            logger.info("Loaded %s (%d chars)", path.name, sum(len(d.page_content) for d in loaded))
        except Exception as exc:
            logger.warning("Could not load %s: %s", path.name, exc)

    logger.info("Total documents loaded: %d", len(docs))
    return docs


def _split_documents(docs: List[Document]) -> List[Document]:
    """Chunk documents with overlap to preserve context."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    logger.info("Total chunks after splitting: %d", len(chunks))
    return chunks


# ── Singletons ────────────────────────────────────────────────────────────────
# The embedding model and the loaded vectorstore are each created only ONCE
# per process lifetime, then reused for every subsequent query.
_embeddings_instance: HuggingFaceEmbeddings | None = None
_vectorstore_instance: FAISS | None = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Return the process-wide HuggingFaceEmbeddings singleton."""
    global _embeddings_instance
    if _embeddings_instance is None:
        logger.info("Initialising embedding model '%s' (once per process)…", EMBEDDING_MODEL)
        _embeddings_instance = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings_instance


def build_vectorstore(data_dir: Path = DATA_DIR) -> FAISS:
    """Ingest documents and return a FAISS vectorstore."""
    global _vectorstore_instance
    embeddings = _get_embeddings()

    docs = _load_documents(data_dir)
    chunks = _split_documents(docs)

    logger.info("Building FAISS index with model '%s'…", EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Persist to disk so we don't re-embed on every startup
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(FAISS_INDEX_DIR))
    logger.info("FAISS index saved to %s", FAISS_INDEX_DIR)

    # Update the in-memory cache too
    _vectorstore_instance = vectorstore
    return vectorstore


def load_vectorstore() -> FAISS:
    """
    Return the FAISS vectorstore, loading from disk only on the first call.
    Subsequent calls return the cached in-memory instance immediately.
    """
    global _vectorstore_instance
    if _vectorstore_instance is not None:
        return _vectorstore_instance

    if not FAISS_INDEX_DIR.exists():
        raise RuntimeError(
            "FAISS index not found. Call POST /ingest first."
        )

    embeddings = _get_embeddings()
    _vectorstore_instance = FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    logger.info("FAISS index loaded from %s (cached for this session)", FAISS_INDEX_DIR)
    return _vectorstore_instance
