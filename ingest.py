#!/usr/bin/env python3
"""
ingest.py — Standalone CLI script for document ingestion.

Loads all .txt healthcare documents from the docs/ folder (or a custom path),
chunks them, embeds with HuggingFace sentence-transformers, and persists a
FAISS vector index to faiss_index/.

Usage:
    python ingest.py                         # uses default docs/ folder
    python ingest.py --docs-dir /path/to/docs
    python ingest.py --docs-dir docs/ --verbose

This is a convenience script for development/testing — it does the same work
as calling  POST /ingest  but without needing the FastAPI server running.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

# ── Make sure the app package is importable from the project root ─────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import FAISS_INDEX_DIR, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
from app.ingestion import _load_documents, _split_documents, build_vectorstore


# ── Logging ───────────────────────────────────────────────────────────────────
def _setup_logging(verbose: bool) -> logging.Logger:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("ingest")


# ── Banner ────────────────────────────────────────────────────────────────────
BANNER = """
╔══════════════════════════════════════════════════════════╗
║         MedAssist — Document Ingestion Pipeline          ║
║         Healthcare AI Assistant                          ║
╚══════════════════════════════════════════════════════════╝
"""


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest healthcare .txt documents into the FAISS vector store.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=PROJECT_ROOT / "docs",
        metavar="PATH",
        help="Path to the folder containing .txt documents (default: ./docs)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG-level logging for detailed output.",
    )
    args = parser.parse_args()

    logger = _setup_logging(args.verbose)
    print(BANNER)

    docs_dir: Path = args.docs_dir.resolve()

    # ── Validate docs directory ───────────────────────────────────────────────
    if not docs_dir.exists():
        logger.error("❌  Docs directory not found: %s", docs_dir)
        logger.error("    Create the folder and add .txt healthcare documents, then retry.")
        sys.exit(1)

    txt_files = list(docs_dir.glob("*.txt"))
    if not txt_files:
        logger.error("❌  No .txt files found in: %s", docs_dir)
        sys.exit(1)

    # ── Config summary ────────────────────────────────────────────────────────
    print("─" * 60)
    print(f"  📂  Docs directory  : {docs_dir}")
    print(f"  📄  Files found     : {len(txt_files)}")
    print(f"  🧠  Embedding model : {EMBEDDING_MODEL}")
    print(f"  ✂️   Chunk size      : {CHUNK_SIZE}  |  Overlap: {CHUNK_OVERLAP}")
    print(f"  💾  FAISS index dir : {FAISS_INDEX_DIR}")
    print("─" * 60)
    print()

    # ── List discovered files ─────────────────────────────────────────────────
    logger.info("📄 Documents discovered:")
    for f in sorted(txt_files):
        size_kb = f.stat().st_size / 1024
        logger.info("    %-30s  (%.1f KB)", f.name, size_kb)
    print()

    # ── Step 1: Load ──────────────────────────────────────────────────────────
    logger.info("🔄 Step 1/3 — Loading documents…")
    t0 = time.perf_counter()
    try:
        docs = _load_documents(docs_dir)
    except FileNotFoundError as exc:
        logger.error("❌  Load failed: %s", exc)
        sys.exit(1)
    load_time = time.perf_counter() - t0
    total_chars = sum(len(d.page_content) for d in docs)
    logger.info(
        "    ✅ Loaded %d document(s)  |  %.1f KB total text  |  %.2fs",
        len(docs), total_chars / 1024, load_time,
    )
    print()

    # ── Step 2: Chunk ─────────────────────────────────────────────────────────
    logger.info("✂️  Step 2/3 — Splitting into chunks…")
    t1 = time.perf_counter()
    chunks = _split_documents(docs)
    split_time = time.perf_counter() - t1
    logger.info(
        "    ✅ Created %d chunks  |  %.2fs",
        len(chunks), split_time,
    )
    print()

    # ── Step 3: Embed & index ─────────────────────────────────────────────────
    logger.info("🔢 Step 3/3 — Embedding & building FAISS index…")
    logger.info("    (First run downloads the model ~90 MB — subsequent runs are instant)")
    t2 = time.perf_counter()
    try:
        build_vectorstore(docs_dir)
    except Exception as exc:
        logger.error("❌  Embedding/indexing failed: %s", exc)
        sys.exit(1)
    embed_time = time.perf_counter() - t2
    logger.info("    ✅ FAISS index built  |  %.2fs", embed_time)
    print()

    # ── Verification ──────────────────────────────────────────────────────────
    if FAISS_INDEX_DIR.exists():
        index_files = list(FAISS_INDEX_DIR.iterdir())
        logger.info("✅ Index verified at: %s", FAISS_INDEX_DIR)
        for f in index_files:
            logger.info("    %s  (%.1f KB)", f.name, f.stat().st_size / 1024)
    else:
        logger.error("❌  FAISS index directory not found after build — something went wrong.")
        sys.exit(1)

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = load_time + split_time + embed_time
    print()
    print("─" * 60)
    print("  ✅  INGESTION COMPLETE")
    print(f"  📄  Documents loaded : {len(docs)}")
    print(f"  ✂️   Chunks created   : {len(chunks)}")
    print(f"  ⏱️   Total time       : {total_time:.2f}s")
    print(f"  💾  Index saved to   : {FAISS_INDEX_DIR}")
    print("─" * 60)
    print()
    print("  🚀 You can now start the API server and call POST /ask")
    print("     uvicorn app.main:app --reload --port 8000")
    print()


if __name__ == "__main__":
    main()
