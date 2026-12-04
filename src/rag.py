"""Step 5 - RAG answer generation: retrieve chunks, build a grounded prompt, ask Gemini.

Pipeline for one question:
  1. Retriever.search() -> top-k chunks with cosine scores.
  2. Guard 1 (retrieval): if the best score < MIN_SCORE, the document does not
     cover the question -> return the refusal without calling the LLM.
  3. Build the prompt: strict system instruction + numbered context passages
     [1]..[k] (each with its section title) + the question.
  4. Gemini (temperature 0) answers using only the passages and cites them as [n].
  5. Guard 2 (generation): the system instruction makes the model reply with
     an exact refusal sentence when the passages do not contain the answer. This
     catches near-topic questions that get past guard 1 ("healthcare in the US").
  6. Return the answer plus the sources, marking which ones the answer cited.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from .config import DEFAULT_GEMINI_MODEL, ENV_FILE, TEMPERATURE, TOP_K
from .search import Retriever, SearchResult

REFUSAL = "I could not find this in the PIB document on India's Health Transformation."

SYSTEM_INSTRUCTION = f"""You answer questions about India's health sector using ONLY the numbered \
context passages, which come from one Press Information Bureau (PIB) backgrounder titled \
"India's Health Transformation".

Rules:
1. Use only facts stated in the passages. Do not use outside knowledge, do not guess, and do not \
combine passages into claims that neither of them states.
2. Copy numbers, dates and scheme names exactly as written, including qualifiers like \
"over", "about" or "as of June 5, 2026".
3. Every sentence and every bullet that states a fact MUST end with the number(s) of the \
supporting passage in square brackets, e.g. [1] or [2][3]. Do not add citations to a statement \
that something is not covered.
4. Keep the answer short and clear: 1-4 sentences, or a few bullets for lists.
5. If the passages do not contain the answer, reply with exactly this sentence and nothing else:
{REFUSAL}
6. If the passages answer only part of the question, answer that part and say plainly that the \
document does not cover the rest.
7. If the question asks for a list or a number of items and the passages contain only some of \
them, give those and say the remaining ones are not in the retrieved passages. Never state a \
count that you do not fully list.

Example of the expected format:
Question: What does the scheme cover?
Answer:
The scheme covers:
- Free consultations at public facilities [2]
- Hospitalisation costs up to the stated limit [2][4]"""


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list[SearchResult] = field(default_factory=list)
    cited: set[int] = field(default_factory=set)  # passage numbers (1-based) the answer cited
    refused: bool = False
    used_llm: bool = False
    error: str | None = None


def build_prompt(question: str, results: list[SearchResult]) -> str:
    passages = "\n\n".join(
        f"[{i}] Section: {r.title}\n{r.chunk['text']}" for i, r in enumerate(results, start=1)
    )
    return f"Context passages:\n\n{passages}\n\nQuestion: {question}\n\nAnswer:"


class GeminiLLM:
    """Thin wrapper over the google-genai SDK with retries for free-tier rate limits."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        load_dotenv(ENV_FILE)
        key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not key or key == "your-key-here":
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        from google import genai  # imported here so search-only use needs no API package
        from google.genai import types

        # Timeout (ms) so a stuck request fails cleanly instead of hanging the UI
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60_000))
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL

    def generate(self, system: str, prompt: str, retries: int = 3) -> str:
        from google.genai import errors, types

        config = types.GenerateContentConfig(system_instruction=system, temperature=TEMPERATURE)
        for attempt in range(retries + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=config)
                return (resp.text or "").strip()
            except errors.APIError as exc:
                # 429 = rate limited, 5xx = temporary server problem: wait and retry
                if attempt < retries and (exc.code == 429 or (exc.code or 0) >= 500):
                    time.sleep(2 ** attempt * 2)
                    continue
                raise
        raise RuntimeError("unreachable")


class RAGPipeline:
    def __init__(self, llm: GeminiLLM | None = None, retriever: Retriever | None = None) -> None:
        self.retriever = retriever or Retriever()
        self._llm = llm

    @property
    def llm(self) -> GeminiLLM:
        if self._llm is None:  # created lazily so off-topic questions work without a key
            self._llm = GeminiLLM()
        return self._llm

    def ask(self, question: str, k: int = TOP_K) -> RAGAnswer:
        question = question.strip()
        results = self.retriever.search(question, k=k)

        if not Retriever.is_relevant(results):  # Guard 1
            return RAGAnswer(question, REFUSAL, results, refused=True)

        try:
            text = self.llm.generate(SYSTEM_INSTRUCTION, build_prompt(question, results))
        except Exception as exc:  # network/API/key problems: still show what was retrieved
            return RAGAnswer(question, "The answer could not be generated (LLM error). "
                             "The most relevant passages are listed below.",
                             results, error=f"{type(exc).__name__}: {exc}")

        refused = REFUSAL.lower().rstrip(".") in text.lower()  # Guard 2
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(results)}
        return RAGAnswer(question, text, results, cited=cited, refused=refused, used_llm=True)


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What does AB-PMJAY cover?"
    res = RAGPipeline().ask(q)
    print(f"Q: {res.question}\n\n{res.answer}\n")
    if res.error:
        print(f"[error] {res.error}\n")
    for i, r in enumerate(res.sources, start=1):
        star = "*" if i in res.cited else " "
        print(f" {star}[{i}] {r.score:.3f}  {r.matched_section}")
