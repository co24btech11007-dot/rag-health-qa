"""Step 4 - Semantic search: find the top-k chunks most similar to a question.

How a question is scored against the index:
  1. Embed the question (with the BGE query instruction) -> unit vector q.
  2. scores = E @ q   - one dot product per section vector. Since all vectors
     are L2-normalised, each dot product is exactly the cosine similarity.
  3. A chunk's score = max over its section vectors (np.maximum.at groups the
     section scores by chunk id). A chunk is relevant if *any* of its
     sections matches the question well.
  4. Sort chunks by score and return the top-k, with the section that matched best
     so the UI can show *why* a chunk was retrieved.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chunk import load_chunks
from .config import MIN_SCORE, TOP_K
from .embed import embed_query, load_index


@dataclass
class SearchResult:
    chunk: dict
    score: float          # cosine similarity of the best-matching section
    matched_section: str  # title of that section

    @property
    def title(self) -> str:
        return self.chunk["title"]

    @property
    def matched_text(self) -> str:
        """Body text of the best-matching section (for snippets in the UI)."""
        return next(p["text"] for p in self.chunk["parts"] if p["title"] == self.matched_section)


class Retriever:
    """Loads chunks + vectors once; `search` is then a single matrix-vector product."""

    def __init__(self) -> None:
        self.chunks = load_chunks()
        self.embeddings, self.vector_chunk_ids = load_index(self.chunks)
        # Section title of every vector, in the same row order embed.py used
        self.vector_sections = [p["title"] for c in self.chunks for p in c["parts"]]
        assert len(self.vector_sections) == len(self.embeddings), "index/chunks mismatch"

    def search(self, question: str, k: int = TOP_K) -> list[SearchResult]:
        q = embed_query(question)
        section_scores = self.embeddings @ q                      # (n_vectors,)

        chunk_scores = np.full(len(self.chunks), -1.0, dtype=np.float32)
        np.maximum.at(chunk_scores, self.vector_chunk_ids, section_scores)

        top = np.argsort(-chunk_scores)[:k]
        results = []
        for cid in top:
            rows = np.flatnonzero(self.vector_chunk_ids == cid)
            best_row = rows[np.argmax(section_scores[rows])]
            results.append(SearchResult(self.chunks[cid], float(chunk_scores[cid]),
                                        self.vector_sections[best_row]))
        return results

    @staticmethod
    def is_relevant(results: list[SearchResult], min_score: float = MIN_SCORE) -> bool:
        """False when even the best match is too weak: the document likely doesn't cover it."""
        return bool(results) and results[0].score >= min_score


if __name__ == "__main__":
    import sys

    retriever = Retriever()
    question = " ".join(sys.argv[1:]) or "What does AB-PMJAY cover?"
    results = retriever.search(question)
    print(f"Q: {question}  (relevant: {retriever.is_relevant(results)})")
    for r in results:
        print(f"  {r.score:.3f}  [{r.chunk['id']}] {r.matched_section}  <- {r.title[:70]}")
