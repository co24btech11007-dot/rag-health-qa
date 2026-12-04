"""Command-line Q&A over the PIB "India's Health Transformation" backgrounder.

    python cli.py                                  # interactive mode
    python cli.py "What does AB-PMJAY cover?"      # answer one question and exit
    python cli.py --context "What is ABHA?"        # also print the retrieved text
"""
from __future__ import annotations

import argparse
import os
import sys
import textwrap
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore")

from src.config import TOP_K  # noqa: E402
from src.rag import RAGAnswer, RAGPipeline  # noqa: E402

WIDTH = 92


def snippet(text: str, n: int = 160) -> str:
    body = " ".join(text.split())
    return body[:n].rsplit(" ", 1)[0] + "..." if len(body) > n else body


def print_answer(res: RAGAnswer, show_context: bool) -> None:
    print()
    for para in res.answer.splitlines():
        print(textwrap.fill(para, WIDTH, subsequent_indent="  ") if para.strip() else "")
    if res.error:
        print(f"\n[error] {res.error}")

    if res.refused:
        print("\nClosest passages (not used in an answer; score = cosine similarity)")
    else:
        print("\nSources  (* = cited in the answer, score = cosine similarity)")
    for i, r in enumerate(res.sources, start=1):
        mark = "*" if i in res.cited else " "
        print(f" {mark}[{i}] {r.score:.2f}  {r.matched_section}")
        print(textwrap.fill(snippet(r.matched_text), WIDTH, initial_indent="          ",
                            subsequent_indent="          "))
        if show_context:
            print(textwrap.indent(r.chunk["text"], "          | "))
    if not res.used_llm and res.refused:
        print("\n(no passage was similar enough, so the LLM was not called)")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*", help="question to answer (omit for interactive mode)")
    parser.add_argument("-k", type=int, default=TOP_K, help=f"chunks to retrieve (default {TOP_K})")
    parser.add_argument("--context", action="store_true", help="print the full retrieved chunks")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles: show ₹, –, ’ correctly

    print("Loading index and embedding model...", flush=True)
    rag = RAGPipeline()

    if args.question:
        print_answer(rag.ask(" ".join(args.question), k=args.k), args.context)
        return

    print("Ask about India's health transformation (PIB backgrounder). Type 'exit' to quit.\n")
    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            print_answer(rag.ask(question, k=args.k), args.context)


if __name__ == "__main__":
    main()
