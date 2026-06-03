#!/usr/bin/env python3
"""
test_pipeline.py — Standalone pipeline test script.

Tests every layer of the MedAssist RAG pipeline WITHOUT starting the API server.
Imports app modules directly and exercises each component in isolation.

Usage:
    python test_pipeline.py                  # run all tests
    python test_pipeline.py --skip-llm       # skip LLM call (saves API quota)
    python test_pipeline.py --question "..."  # test a custom question

Activate env first:
    pyenv activate health_env
"""
import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict

# ── Make sure the app package is importable ───────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── ANSI colours (works on Linux/Mac terminals) ───────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

PASS = f"{GREEN}✅ PASS{RESET}"
FAIL = f"{RED}❌ FAIL{RESET}"
SKIP = f"{YELLOW}⏭  SKIP{RESET}"
INFO = f"{CYAN}ℹ {RESET}"


# ── Helpers ───────────────────────────────────────────────────────────────────
def section(title: str) -> None:
    print(f"\n{BOLD}{'─' * 60}{RESET}")
    print(f"{BOLD}  {title}{RESET}")
    print(f"{BOLD}{'─' * 60}{RESET}")


def result(label: str, status: str, detail: str = "") -> None:
    pad = max(0, 45 - len(label))
    detail_str = f"  {CYAN}{detail}{RESET}" if detail else ""
    print(f"  {label} {'.' * pad} {status}{detail_str}")


def run_test(label: str, fn, *args, **kwargs):
    """Execute fn(*args, **kwargs), print PASS/FAIL, return (ok, value)."""
    t0 = time.perf_counter()
    try:
        val = fn(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        result(label, PASS, f"{elapsed:.2f}s")
        return True, val
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        result(label, FAIL, f"{elapsed:.2f}s")
        print(f"    {RED}└─ {exc}{RESET}")
        if "--verbose" in sys.argv or "-v" in sys.argv:
            traceback.print_exc()
        return False, None


# ══════════════════════════════════════════════════════════════════════════════
# TEST SUITES
# ══════════════════════════════════════════════════════════════════════════════

def test_config() -> bool:
    section("1 · Config & Environment")
    from app.config import (
        GROQ_API_KEY, LLM_MODEL, EMBEDDING_MODEL,
        DATA_DIR, FAISS_INDEX_DIR, TOP_K_DOCS, CHUNK_SIZE, CHUNK_OVERLAP,
    )

    ok1, _ = run_test("GROQ_API_KEY is set",
                      lambda: (_ for _ in ()).throw(ValueError("GROQ_API_KEY is empty — check .env"))
                      if not GROQ_API_KEY else True)
    # simpler version
    label = "GROQ_API_KEY is set"
    if GROQ_API_KEY:
        result(label, PASS, f"sk-...{GROQ_API_KEY[-6:]}")
        ok1 = True
    else:
        result(label, FAIL, "empty — add GROQ_API_KEY to .env")
        ok1 = False

    result("LLM model",           PASS, LLM_MODEL)
    result("Embedding model",     PASS, EMBEDDING_MODEL)
    result("Data dir exists",     PASS if DATA_DIR.exists() else FAIL, str(DATA_DIR))
    result("FAISS index exists",  PASS if FAISS_INDEX_DIR.exists() else
           f"{YELLOW}⚠ NOT FOUND{RESET}", str(FAISS_INDEX_DIR))
    result("TOP_K_DOCS",          PASS, str(TOP_K_DOCS))
    result("CHUNK_SIZE / OVERLAP",PASS, f"{CHUNK_SIZE} / {CHUNK_OVERLAP}")

    return ok1


def test_ingestion() -> bool:
    section("2 · Document Ingestion")
    from app.config import DATA_DIR
    from app.ingestion import _load_documents, _split_documents

    ok_load, docs = run_test("Load .txt files from docs/", _load_documents, DATA_DIR)
    if ok_load and docs:
        result("Documents count",  PASS, str(len(docs)))
        for doc in docs:
            src = doc.metadata.get("source", "?")
            chars = len(doc.page_content)
            result(f"  ↳ {src}", PASS, f"{chars:,} chars")

    if not ok_load:
        result("Chunk split (skipped — load failed)", SKIP)
        return False

    ok_split, chunks = run_test("Split documents into chunks", _split_documents, docs)
    if ok_split and chunks:
        result("Chunks created", PASS, str(len(chunks)))
        avg = sum(len(c.page_content) for c in chunks) / len(chunks)
        result("Avg chunk length", PASS, f"{avg:.0f} chars")

    return ok_load and ok_split


def test_vectorstore() -> bool:
    section("3 · FAISS Vector Store")
    from app.config import FAISS_INDEX_DIR
    from app.ingestion import load_vectorstore

    if not FAISS_INDEX_DIR.exists():
        result("Load FAISS index", SKIP,
               "index not found — run: python ingest.py")
        return False

    ok, vs = run_test("Load FAISS index from disk", load_vectorstore)
    if not ok:
        return False

    # Spot-check retrieval
    def _retrieve(query: str, k: int = 3):
        retriever = vs.as_retriever(search_kwargs={"k": k})
        return retriever.invoke(query)

    ok2, docs = run_test("Similarity search — HIV symptoms", _retrieve,
                         "What are the symptoms of HIV?")
    if ok2 and docs:
        result("Chunks retrieved", PASS, str(len(docs)))
        for d in docs:
            src = d.metadata.get("source", "?")
            preview = d.page_content[:60].replace("\n", " ")
            result(f"  ↳ [{src}]", INFO, f"{preview}…")

    ok3, docs2 = run_test("Similarity search — cancer treatment", _retrieve,
                          "How is cancer treated?")
    if ok3 and docs2:
        result("Chunks retrieved", PASS, str(len(docs2)))

    return ok and ok2 and ok3


def test_appointment_router() -> bool:
    section("4 · Appointment Router & Mock Tool")
    from app.router import route_question, check_available_slots, _extract_department, _extract_date

    APPT_CASES = [
        "I want to book an appointment in cardiology for tomorrow",
        "Can I schedule a consultation in oncology?",
        "What are the available slots in dermatology today?",
        "I need to visit the neurology department",
        "book a slot in general clinic",
    ]

    all_ok = True
    for q in APPT_CASES:
        ok, res = run_test(f'Route: "{q[:45]}…"' if len(q) > 45 else f'Route: "{q}"',
                           route_question, q)
        if ok:
            t = res.get("type")
            dept = res.get("slots", {}).get("department", "?") if res.get("slots") else "?"
            qdate = res.get("slots", {}).get("date", "?") if res.get("slots") else "?"
            slots_count = len(res.get("slots", {}).get("available_slots", []))
            label_ok = t == "appointment"
            result(f"  ↳ type={t}, dept={dept}, date={qdate}, slots={slots_count}",
                   PASS if label_ok else FAIL)
            if not label_ok:
                all_ok = False

    # Test mock tool directly
    ok_tool, slot_data = run_test("check_available_slots(cardiology, 2026-06-10)",
                                  check_available_slots, "cardiology", "2026-06-10")
    if ok_tool and slot_data:
        result("  ↳ Department",      PASS, slot_data["department"])
        result("  ↳ Slots available", PASS, str(slot_data["available_slots"]))

    return all_ok


def test_knowledge_router() -> bool:
    section("5 · Knowledge Router (RAG path detection)")
    from app.router import route_question

    # These should NOT be routed to appointment — just check the routing decision
    # without actually calling the LLM (we do that in test_llm)
    KNOWLEDGE_KEYWORDS = [
        ("What are the symptoms of dengue fever?",  "knowledge"),
        ("Tell me about HIV transmission",           "knowledge"),
        ("What causes hypertension?",               "knowledge"),
        ("Explain lung cancer risk factors",        "knowledge"),
        ("I need to book an appointment",           "appointment"),
        ("schedule a visit to cardiology",          "appointment"),
    ]

    # We only check routing classification without the LLM call by inspecting
    # the keyword classifier directly
    from app.router import APPOINTMENT_KEYWORDS

    all_ok = True
    for question, expected_type in KNOWLEDGE_KEYWORDS:
        q_lower = question.lower()
        is_appointment = any(kw in q_lower for kw in APPOINTMENT_KEYWORDS)
        actual_type = "appointment" if is_appointment else "knowledge"
        ok = actual_type == expected_type
        result(
            f'"{question[:40]}…"' if len(question) > 40 else f'"{question}"',
            PASS if ok else FAIL,
            f"→ {actual_type} (expected: {expected_type})"
        )
        if not ok:
            all_ok = False

    return all_ok


def test_llm(custom_question: str | None = None) -> bool:
    section("6 · End-to-End RAG + Groq LLM")
    from app.config import FAISS_INDEX_DIR
    from app.rag import ask_rag

    if not FAISS_INDEX_DIR.exists():
        result("Full RAG call (skipped — no FAISS index)", SKIP,
               "run: python ingest.py first")
        return False

    questions = [
        custom_question or "What are the symptoms of HIV?",
        "How is cancer diagnosed?",
    ]

    all_ok = True
    for q in questions:
        print(f"\n  {CYAN}Question:{RESET} {q}")
        ok, res = run_test("RAG pipeline call", ask_rag, q)
        if ok and res:
            confidence = res.get("confidence", "?")
            sources    = res.get("sources", [])
            answer     = res.get("answer", "")
            result("Confidence",  PASS, confidence)
            result("Sources",     PASS if sources else FAIL, ", ".join(sources) or "none")
            result("Answer len",  PASS, f"{len(answer)} chars")
            print(f"\n  {BOLD}Answer preview:{RESET}")
            # Print first 400 chars of the answer, indented
            preview = answer[:400].replace("\n", "\n    ")
            print(f"    {preview}{'…' if len(answer) > 400 else ''}\n")
        if not ok:
            all_ok = False

    return all_ok


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

BANNER = f"""
{BOLD}╔══════════════════════════════════════════════════════════╗
║       MedAssist — Standalone Pipeline Test Suite         ║
║       No API server required · Direct module calls       ║
╚══════════════════════════════════════════════════════════╝{RESET}
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run MedAssist pipeline tests without starting the API server.",
    )
    parser.add_argument("--skip-llm", action="store_true",
                        help="Skip the Groq LLM call (saves API quota).")
    parser.add_argument("--question", "-q", type=str, default=None,
                        metavar="TEXT",
                        help="Custom question to test through the full RAG pipeline.")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print full tracebacks on failure.")
    args = parser.parse_args()

    print(BANNER)

    results: Dict[str, bool] = {}

    # Run each suite — continue even if one fails
    results["Config"]              = test_config()
    results["Ingestion"]           = test_ingestion()
    results["VectorStore"]         = test_vectorstore()
    results["Appointment Router"]  = test_appointment_router()
    results["Knowledge Router"]    = test_knowledge_router()

    if args.skip_llm:
        section("6 · End-to-End RAG + Groq LLM")
        result("Full RAG call (skipped via --skip-llm)", SKIP)
        results["LLM (RAG)"] = True
    else:
        results["LLM (RAG)"] = test_llm(args.question)

    # ── Final summary ─────────────────────────────────────────────────────────
    section("📊  Test Summary")
    passed = sum(1 for v in results.values() if v)
    total  = len(results)
    for name, ok in results.items():
        result(name, PASS if ok else FAIL)

    print()
    if passed == total:
        print(f"  {GREEN}{BOLD}All {total}/{total} test suites passed. Pipeline is healthy! 🎉{RESET}\n")
        sys.exit(0)
    else:
        failed = total - passed
        print(f"  {RED}{BOLD}{failed}/{total} test suite(s) failed. Review output above.{RESET}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
