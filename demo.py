#!/usr/bin/env python3
"""
ask.py — Interactive Q&A chat with the MedAssist pipeline.

Type your question and get an answer directly from the knowledge base.
No API server required — calls the pipeline modules directly.

Usage:
    python ask.py                          # interactive loop
    python ask.py -q "What is HIV?"        # single question, then exit

Activate env first:
    pyenv activate health_env
"""
import argparse
import sys
from pathlib import Path

# ── Make app package importable ───────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import FAISS_INDEX_DIR
from app.router import route_question

# ── ANSI colours ─────────────────────────────────────────────────────────────
BOLD   = "\033[1m"
CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
DIM    = "\033[2m"
RESET  = "\033[0m"

BANNER = f"""
{CYAN}{BOLD}╔══════════════════════════════════════════════════════╗
║          MedAssist — Healthcare AI Assistant         ║
║          Powered by Groq · LangChain · FAISS         ║
╚══════════════════════════════════════════════════════╝{RESET}
{DIM}  Knowledge base: {FAISS_INDEX_DIR}
  Type your question and press Enter. Type 'exit' to quit.{RESET}
"""


def print_answer(result: dict) -> None:
    q_type     = result.get("type", "knowledge")
    answer     = result.get("answer", "").strip()
    sources    = result.get("sources", [])
    confidence = result.get("confidence", "")
    slots      = result.get("slots")

    NOT_FOUND = "i could not find this information in the provided documents"
    is_not_found = NOT_FOUND in answer.lower()

    # ── Confidence badge ──────────────────────────────────────────────────────
    badge_map = {
        "high":   f"{GREEN}● HIGH{RESET}",
        "medium": f"{YELLOW}● MEDIUM{RESET}",
        "low":    f"{RED}● LOW{RESET}",
    }
    badge = badge_map.get(confidence, confidence)

    print()
    print(f"  {DIM}{'─' * 54}{RESET}")

    # ── Appointment response ──────────────────────────────────────────────────
    if q_type == "appointment" and slots:
        print(f"  {CYAN}{BOLD}🗓  Appointment Slots{RESET}  {badge}")
        print()
        print(f"  {BOLD}Department:{RESET} {slots.get('department', '')}")
        print(f"  {BOLD}Date:      {RESET} {slots.get('date', '')}")
        print(f"  {BOLD}Available: {RESET}")
        for slot in slots.get("available_slots", []):
            print(f"    • {slot}")
        print()
        print(f"  {DIM}{slots.get('note', '')}{RESET}")

    # ── Not found — clean minimal response ───────────────────────────────────
    elif is_not_found:
        print(f"  {YELLOW}⚠  Not Found{RESET}")
        print()
        print(f"  This question is outside the healthcare knowledge base.")
        print(f"  MedAssist only answers questions based on ingested documents.")

    # ── Knowledge response — full structured answer ───────────────────────────
    else:
        print(f"  {CYAN}{BOLD}💡 Answer{RESET}  {badge}")
        print()
        for line in answer.splitlines():
            print(f"  {line}")
        if sources:
            print()
            print(f"  {DIM}Sources: {', '.join(sources)}{RESET}")

    print(f"  {DIM}{'─' * 54}{RESET}")
    print()



def run_once(question: str) -> None:
    """Ask a single question and print the answer."""
    if not FAISS_INDEX_DIR.exists():
        print(f"\n  {RED}❌ FAISS index not found.{RESET}")
        print(f"     Run  {BOLD}python ingest.py{RESET}  first, then try again.\n")
        sys.exit(1)

    print(f"\n  {DIM}Thinking…{RESET}", end="\r")
    try:
        result = route_question(question)
        print_answer(result)
    except Exception as exc:
        print(f"\n  {RED}❌ Error: {exc}{RESET}\n")
        sys.exit(1)


def run_interactive() -> None:
    """Start an interactive Q&A loop."""
    print(BANNER)

    if not FAISS_INDEX_DIR.exists():
        print(f"  {RED}❌ FAISS index not found.{RESET}")
        print(f"     Run  {BOLD}python ingest.py{RESET}  first to build the knowledge base.\n")
        sys.exit(1)

    print(f"  {GREEN}✅ Knowledge base ready.{RESET} ({FAISS_INDEX_DIR.name}/)\n")

    while True:
        try:
            question = input(f"{CYAN}{BOLD}You:{RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n\n  {DIM}Goodbye!{RESET}\n")
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit", "q", "bye"}:
            print(f"\n  {DIM}Goodbye!{RESET}\n")
            break

        run_once(question)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask a healthcare question and get an answer from the knowledge base.",
    )
    parser.add_argument(
        "--question", "-q",
        type=str,
        default=None,
        metavar="TEXT",
        help="Ask a single question and exit (omit for interactive mode).",
    )
    args = parser.parse_args()

    if args.question:
        print(f"\n  {BOLD}Question:{RESET} {args.question}")
        run_once(args.question)
    else:
        run_interactive()


if __name__ == "__main__":
    main()
