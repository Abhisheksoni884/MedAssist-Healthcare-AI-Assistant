"""
Pydantic schemas for request / response bodies.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── /ingest ───────────────────────────────────────────────────────────────
class IngestResponse(BaseModel):
    status: str = Field(..., description="'success' or 'error'")
    message: str
    documents_loaded: Optional[int] = None
    chunks_created: Optional[int] = None


# ── /ask ──────────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User's healthcare question")


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[str] = Field(default_factory=list)
    confidence: str = Field(..., description="'high', 'medium', or 'low'")
    type: str = Field(..., description="'knowledge' or 'appointment'")
    slots: Optional[Dict[str, Any]] = None


# ── /health ───────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    llm_model: str
    embedding_model: str
