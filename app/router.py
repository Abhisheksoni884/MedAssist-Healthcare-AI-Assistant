"""
Agentic router: classifies incoming questions and dispatches to the
appropriate handler — appointment tool or RAG pipeline.
"""
import logging
import re
from datetime import date, timedelta
from typing import Any, Dict, List

from app.rag import ask_rag

logger = logging.getLogger(__name__)

# ── Keywords that signal an appointment-related query ─────────────────────
APPOINTMENT_KEYWORDS = [
    "appointment", "schedule", "book", "available slot", "available time",
    "visit", "consultation", "clinic", "when can i", "opening hours",
    "department", "book a slot", "reserve",
]


# ── Mock appointment tool ─────────────────────────────────────────────────
def check_available_slots(department: str, query_date: str) -> Dict[str, Any]:
    """
    Mock tool that returns simulated available appointment slots.

    In a real system this would call a scheduling system API.
    """
    mock_slots: Dict[str, List[str]] = {
        "cardiology":    ["09:00 AM", "11:30 AM", "03:00 PM"],
        "oncology":      ["10:00 AM", "02:00 PM"],
        "general":       ["08:30 AM", "12:00 PM", "04:30 PM"],
        "dermatology":   ["09:30 AM", "01:00 PM", "03:30 PM"],
        "neurology":     ["10:30 AM", "02:30 PM"],
        "pulmonology":   ["09:00 AM", "01:30 PM"],
        "infectious":    ["11:00 AM", "03:00 PM", "05:00 PM"],
    }

    dept_key = department.lower()
    # fuzzy match
    matched = next(
        (k for k in mock_slots if k in dept_key or dept_key in k), "general"
    )
    slots = mock_slots[matched]

    return {
        "department": matched.title(),
        "date": query_date,
        "available_slots": slots,
        "note": "Please call the front desk to confirm your appointment.",
    }


def _extract_department(question: str) -> str:
    """Very simple keyword extraction for department name."""
    departments = [
        "cardiology", "oncology", "dermatology", "neurology",
        "pulmonology", "infectious", "general",
    ]
    q_lower = question.lower()
    for dept in departments:
        if dept in q_lower:
            return dept
    return "general"


def _extract_date(question: str) -> str:
    """Try to extract or infer a date from the question."""
    today = date.today()
    q_lower = question.lower()
    if "tomorrow" in q_lower:
        return str(today + timedelta(days=1))
    if "today" in q_lower:
        return str(today)
    # Look for a YYYY-MM-DD pattern
    match = re.search(r"\d{4}-\d{2}-\d{2}", question)
    if match:
        return match.group()
    # Default: next business day
    return str(today + timedelta(days=1))


# ── Router ────────────────────────────────────────────────────────────────
def route_question(question: str) -> Dict[str, Any]:
    """
    Route a question to the correct handler.

    Returns a unified response dict:
      {
        "type":       "appointment" | "knowledge",
        "answer":     str,
        "sources":    [str, ...],         # only for knowledge
        "confidence": str,                # only for knowledge
        "slots":      dict | None,        # only for appointment
      }
    """
    q_lower = question.lower()
    is_appointment = any(kw in q_lower for kw in APPOINTMENT_KEYWORDS)

    if is_appointment:
        logger.info("Router → appointment tool")
        department = _extract_department(question)
        query_date = _extract_date(question)
        slots_info = check_available_slots(department, query_date)

        answer = (
            f"Available slots in {slots_info['department']} on {slots_info['date']}:\n"
            + "\n".join(f"  • {s}" for s in slots_info["available_slots"])
            + f"\n\n{slots_info['note']}"
        )
        return {
            "type": "appointment",
            "answer": answer,
            "sources": [],
            "confidence": "high",
            "slots": slots_info,
        }

    # Default: knowledge RAG
    logger.info("Router → RAG pipeline")
    rag_result = ask_rag(question)
    return {
        "type": "knowledge",
        "answer": rag_result["answer"],
        "sources": rag_result["sources"],
        "confidence": rag_result["confidence"],
        "slots": None,
    }
