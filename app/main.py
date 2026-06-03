"""
FastAPI application — MedAssist Healthcare AI Assistant.

Architecture:
  - RAG pipeline  : FAISS retrieval → Groq LLM (Llama-3.3-70b) → cited answer
  - Agentic router: keyword classifier → appointment tool | RAG pipeline
  - Embeddings    : HuggingFace sentence-transformers (local, no API key)

Endpoints:
  POST /ingest  → load & chunk docs from docs/ → embed → persist FAISS index
  POST /ask     → route question → RAG pipeline or appointment slot tool
  GET  /health  → liveness + index readiness check
"""
import logging
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import FAISS_INDEX_DIR, LLM_MODEL, EMBEDDING_MODEL
from app.ingestion import build_vectorstore, load_vectorstore, _load_documents, _split_documents, DATA_DIR
from app.router import route_question
from app.schemas import AskRequest, AskResponse, HealthResponse, IngestResponse

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan (startup) ───────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Healthcare AI Assistant starting up…")
    if FAISS_INDEX_DIR.exists():
        logger.info("Existing FAISS index found at %s", FAISS_INDEX_DIR)
    else:
        logger.info(
            "No FAISS index found. Call POST /ingest to build the index."
        )
    yield
    logger.info("Application shutting down.")


# ── OpenAPI tag metadata ──────────────────────────────────────────────────────
TAGS_METADATA = [
    {
        "name": "Ingestion",
        "description": (
            "**Document ingestion pipeline.** Load `.txt` files from the `docs/` folder, "
            "split them into overlapping chunks, embed with HuggingFace sentence-transformers, "
            "and persist a local FAISS vector index. Must be called **before** `/ask`."
        ),
    },
    {
        "name": "Q&A",
        "description": (
            "**Agentic question-answering endpoint.** Routes each question through a keyword "
            "classifier: appointment-related queries are handled by a mock scheduling tool, "
            "while knowledge queries run through the full RAG pipeline "
            "(FAISS retrieval → Groq LLM → cited answer with confidence level)."
        ),
    },
    {
        "name": "Health",
        "description": (
            "**Liveness & readiness probe.** Returns service status, FAISS index readiness, "
            "active LLM model name, and embedding model name."
        ),
    },
]


# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="MedAssist — Healthcare AI Assistant",
    description="""
## 🏥 MedAssist — RAG-Powered Healthcare AI

A **Retrieval-Augmented Generation (RAG)** assistant that answers healthcare questions
**exclusively from an ingested document knowledge base** — never from model memory.

A professional RAG-based healthcare AI assistant.

---

### ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| **LLM** | Groq — `llama-3.3-70b-versatile` |
| **Embeddings** | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (local) |
| **Vector DB** | FAISS (persisted to `faiss_index/`) |
| **Orchestration** | LangChain LCEL chains |
| **Framework** | FastAPI + Uvicorn |

---

### 🚀 Quick Start

```bash
# 1. Ingest documents (required first step)
POST /ingest

# 2. Ask a question
POST /ask  →  { "question": "What are the symptoms of HIV?" }

# 3. Check health
GET  /health
```

---

### 🔒 PHI & HIPAA Awareness

- Does **not** store patient data or personal health information (PHI).
- Prompt explicitly prohibits medical diagnosis or prescription advice.
- All documents are synthetic/public health information only.
""",
    version="1.0.0",
    contact={
        "name": "Healthcare AI Team",
        "url": "https://city-general-hospital.com",
    },
    license_info={
        "name": "MIT",
    },
    openapi_tags=TAGS_METADATA,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── POST /ingest ─────────────────────────────────────────────────────────────
@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest():
    """
    Load all .txt documents from the **docs/** folder,
    chunk them, embed with HuggingFace, and store in a local FAISS index.
    """
    try:
        docs = _load_documents(DATA_DIR)
        chunks = _split_documents(docs)
        build_vectorstore(DATA_DIR)
        logger.info("Ingestion complete: %d docs → %d chunks", len(docs), len(chunks))
        return IngestResponse(
            status="success",
            message="Documents ingested and FAISS index built successfully.",
            documents_loaded=len(docs),
            chunks_created=len(chunks),
        )
    except FileNotFoundError as exc:
        logger.error("Ingestion failed: %s", exc)
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Ingestion error: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")


# ── POST /ask ────────────────────────────────────────────────────────────────
@app.post("/ask", response_model=AskResponse, tags=["Q&A"])
async def ask(payload: AskRequest):
    """
    Answer a healthcare question using the RAG pipeline or the appointment tool.

    - **Appointment-related** questions → mocked slot availability tool.
    - **Knowledge-related** questions → RAG pipeline over ingested documents.

    Returns the answer, source documents, and a confidence level.
    """
    if not FAISS_INDEX_DIR.exists():
        raise HTTPException(
            status_code=503,
            detail="Knowledge base not ready. Please call POST /ingest first.",
        )
    try:
        result = route_question(payload.question)
        return AskResponse(
            question=payload.question,
            answer=result["answer"],
            sources=result["sources"],
            confidence=result["confidence"],
            type=result["type"],
            slots=result.get("slots"),
        )
    except Exception as exc:
        logger.error("Ask error: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Failed to process question: {exc}")


# ── GET /health ──────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """Liveness check — returns index readiness, LLM model, and embedding model."""
    index_ready = FAISS_INDEX_DIR.exists()
    return HealthResponse(
        status="ok",
        index_ready=index_ready,
        llm_model=LLM_MODEL,
        embedding_model=EMBEDDING_MODEL,
    )
