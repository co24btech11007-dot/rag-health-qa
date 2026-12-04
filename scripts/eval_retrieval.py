"""Retrieval evaluation: does semantic search find the right section, and where
should the "not in the document" threshold (MIN_SCORE) sit?

Each in-scope question is paraphrased (not copied from the page), so this tests
meaning, not keyword overlap. `gold` is the section title that holds the answer.
Out-of-scope questions are not covered by the PIB page; their best score should
fall below MIN_SCORE.

Run:  python -m scripts.eval_retrieval
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MIN_SCORE, TOP_K  # noqa: E402
from src.search import Retriever  # noqa: E402

IN_SCOPE = [
    ("How much yearly health insurance cover does a poor family get under the government scheme?",
     "Pillar 1: Public Health Insurance Through Ayushman Bharat – Pradhan Mantri Jan Aarogya Yojana (AB-PMJAY)"),
    ("Are people above 70 covered by Ayushman Bharat?",
     "Pillar 1: Public Health Insurance Through Ayushman Bharat – Pradhan Mantri Jan Aarogya Yojana (AB-PMJAY)"),
    ("What features does the mobile app for PM-JAY beneficiaries offer?", "Ayushman App"),
    ("Tell me about the woman from Bihar who got heart surgery for free", "A Second Chance at Life"),
    ("What services are available at Ayushman Arogya Mandirs?",
     "Pillar 2: Primary Care Through Ayushman Arogya Mandirs (AAM)"),
    ("What is the budget of the health infrastructure mission launched in 2021?",
     "Pillar 3: Pandemic Preparedness Through PM-ABHIM"),
    ("What is the 14-digit health ID?",
     "Pillar 4: Digital Health Ecosystem Through Ayushman Bharat Digital Mission (ABDM)"),
    ("Which scheme gives pregnant women free antenatal check-ups?",
     "Maternal and Child Healthcare under National Health Mission"),
    ("How many home visits do ASHA workers make after a baby is born?", "Child Health"),
    ("What is the catch-up vaccination programme for children who missed vaccines?",
     "Mission Indradhanush"),
    ("Is there a digital platform that records every vaccination?", "U-WIN"),
    ("What are Nikshay Mitras and how do they help TB patients?", "Tuberculosis"),
    ("By what year does India plan to eliminate malaria?", "Malaria"),
    ("How much has the case fatality rate of Japanese Encephalitis fallen?",
     "Other Communicable Diseases"),
    ("How many vaccine doses were given during the coronavirus pandemic?",
     "COVID-19 and Pandemic Response"),
    ("How many people have been screened for diabetes and hypertension?",
     "Early Detection and Screening"),
    ("Does the government provide free kidney dialysis?", "Treatment and Care"),
    ("What is the phone number of the quitline for smokers?", "Tobacco Control"),
    ("Where can I buy cheap generic medicines?",
     "Providing Affordable Medicines and Emergency Transport"),
    ("Which state first implemented free diagnostics?", "Free Diagnostics Initiative"),
    ("Which ambulance number should I dial for an accident?", "Free Diagnostics Initiative"),
    ("How many telemedicine consultations has eSanjeevani handled?",
     "eSanjeevani: National Telemedicine Service"),
    ("Is there a helpline for mental health counselling?", "Tele-MANAS: Mental Health on the Phone"),
    ("Are drones used to deliver medicines?", "i-DRONE for Medicine Delivery"),
    ("How is AI being used to detect tuberculosis?",
     "Transforming Healthcare Delivery Through Artificial Intelligence"),
    ("How many nursing seats are there now?", "Medical Education and Workforce"),
    ("What is the AYUSH visa?", "Alternative Healthcare"),
]

OUT_OF_SCOPE = [
    "Who won the cricket world cup?",
    "What is the capital of France?",
    "How do I bake a chocolate cake?",
    "What is the price of Bitcoin today?",
    "Explain how a transformer neural network works",
    "What is the GDP growth rate of Japan?",
    "Which movie won the Oscar for best picture?",
    "What is the healthcare system like in the United States?",
]


def main() -> None:
    retriever = Retriever()
    hits1 = hitsk = 0
    rr = []
    in_scores = []
    print(f"In-scope questions (gold section must be in top-{TOP_K}):\n")
    for question, gold in IN_SCOPE:
        results = retriever.search(question, k=len(retriever.chunks))
        ranks = [i for i, r in enumerate(results) if gold in r.chunk["sections"]]
        rank = ranks[0] + 1 if ranks else None
        hits1 += rank == 1
        hitsk += rank is not None and rank <= TOP_K
        rr.append(1 / rank if rank else 0)
        in_scores.append(results[0].score)
        mark = "OK " if rank == 1 else ("~k " if rank and rank <= TOP_K else "MISS")
        print(f"  {mark} rank={rank}  top={results[0].score:.3f}  {question}")

    out_scores = []
    print("\nOut-of-scope questions (best score should be < MIN_SCORE):\n")
    for question in OUT_OF_SCOPE:
        top = retriever.search(question, k=1)[0].score
        out_scores.append(top)
        # A near-domain question can pass the threshold; the grounded prompt then refuses it.
        print(f"  {'OK ' if top < MIN_SCORE else 'PASS->LLM'} top={top:.3f}  {question}")

    n = len(IN_SCOPE)
    print("\nSummary")
    print(f"  hit@1 = {hits1}/{n} ({hits1 / n:.0%})   hit@{TOP_K} = {hitsk}/{n} ({hitsk / n:.0%})"
          f"   MRR = {statistics.mean(rr):.3f}")
    print(f"  in-scope top score:     min {min(in_scores):.3f}  median {statistics.median(in_scores):.3f}")
    print(f"  out-of-scope top score: max {max(out_scores):.3f}  median {statistics.median(out_scores):.3f}")
    print(f"  MIN_SCORE = {MIN_SCORE}: in-scope rejected = {sum(s < MIN_SCORE for s in in_scores)}, "
          f"out-of-scope accepted = {sum(s >= MIN_SCORE for s in out_scores)}")


if __name__ == "__main__":
    main()
