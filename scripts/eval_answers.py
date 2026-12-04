"""End-to-end answer check (calls Gemini): grounding, citations and refusals.

For each answerable question we check that the answer contains the key fact(s)
exactly as the document states them and cites at least one passage. For
unanswerable questions we check that the system refuses rather than making
something up.

Run:  python -m scripts.eval_answers
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag import RAGPipeline  # noqa: E402

# (question, facts that must appear in the answer)
ANSWERABLE = [
    ("How much insurance cover does AB-PMJAY provide?", ["5 lakh"]),
    ("When was Ayushman Bharat Vay Vandana introduced and for whom?", ["October 2024", "70"]),
    ("How many free services does each Ayushman Arogya Mandir offer?", ["12"]),
    ("What is the financial outlay of PM-ABHIM?", ["64,180"]),
    ("What is ABHA?", ["14-digit"]),
    ("By when does India aim to eliminate malaria?", ["2027"]),
    ("What is the National Tobacco QuitLine number?", ["1800-112-356"]),
    ("How many AMRIT pharmacy outlets are there?", ["255"]),
    ("In how many languages is Tele-MANAS available?", ["20"]),
    ("When was the AYUSH Visa introduced?", ["July 2023"]),
    # Multi-chunk list question: needs 4 different chunks (failed with TOP_K=4)
    ("What are the four pillars of Ayushman Bharat?", ["AB-PMJAY", "Ayushman Arogya Mandirs",
                                                       "PM-ABHIM", "ABDM"]),
]

# Should be refused: either off-topic, or near-topic but not in the document.
UNANSWERABLE = [
    "Who won the cricket world cup?",
    "What is the healthcare system like in the United States?",
    "What is the current Union Health Minister's name?",
    "How much did India spend on health in the 2026 budget as a share of GDP?",
]


def main() -> None:
    rag = RAGPipeline()
    passed = 0
    total = len(ANSWERABLE) + len(UNANSWERABLE)

    print("Answerable questions\n")
    for q, facts in ANSWERABLE:
        r = rag.ask(q)
        missing = [f for f in facts if f not in r.answer]
        ok = not r.refused and not r.error and not missing and bool(r.cited)
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {q}\n       {r.answer.replace(chr(10), ' ')}")
        if not ok:
            print(f"       missing={missing} cited={sorted(r.cited)} refused={r.refused} error={r.error}")
        time.sleep(1)  # stay friendly to free-tier rate limits

    print("\nUnanswerable questions (should be refused)\n")
    for q in UNANSWERABLE:
        r = rag.ask(q)
        ok = r.refused and not r.error
        passed += ok
        how = "LLM refused" if r.used_llm else "blocked by retrieval threshold"
        print(f"[{'PASS' if ok else 'FAIL'}] {q}\n       ({how if ok else 'answered'}) {r.answer.replace(chr(10), ' ')}")
        time.sleep(1)

    print(f"\n{passed}/{total} checks passed")


if __name__ == "__main__":
    main()
