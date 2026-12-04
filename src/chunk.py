"""Step 2 - Chunking: group the document's sections into 200-500 word chunks.

Why not fixed-size windows? A fixed window cuts through the middle of a topic
("...covers Rs. 5 lakh per | family...") and mixes unrelated schemes in one chunk.
We instead build chunks out of whole sections, using the page's own headings.

The problem: about half the sections are shorter than 200 words, so some have
to be merged. Which neighbours should be merged? We choose the grouping with a
small dynamic program (DP) over the ordered list of sections:

  * every chunk must be <= MAX_WORDS (a hard rule);
  * a chunk below MIN_WORDS pays a large penalty (a soft rule that is only broken
    if nothing else works);
  * every heading *inside* a chunk (a section boundary we chose not to cut at)
    pays a cost that depends on the heading's level:
        level 1 (new top-level topic)  -> 10   (avoid mixing topics)
        level 2 (sub-topic)            -> 3
        level 3 (minor head)           -> 1    (cheap: same sub-topic)
    and a small discount when the section joining the chunk is a short one,
    which makes short follow-on pieces (an app box, a case study) attach to
    the topic they belong to.

The DP returns the grouping with the lowest total cost, i.e. chunks that meet
the size limits while crossing as few important headings as possible.
A section longer than MAX_WORDS (none in the current page) is first split at
paragraph boundaries, with one paragraph of overlap between parts.
"""
from __future__ import annotations

import json

from .config import CHUNKS_JSON, MAX_WORDS, MIN_WORDS

LEVEL_COST = {1: 10.0, 2: 3.0, 3: 1.0}
SHORT_SECTION_DISCOUNT = 0.1
UNDERSIZE_PENALTY = 100.0


def _words(text: str) -> int:
    return len(text.split())


def _section_words(section: dict) -> int:
    return _words(section["title"]) + sum(_words(p) for p in section["paragraphs"])


def _split_oversized(section: dict) -> list[dict]:
    """Split a section that is longer than MAX_WORDS at paragraph boundaries."""
    if _section_words(section) <= MAX_WORDS:
        return [section]
    parts, current = [], []
    for para in section["paragraphs"]:
        if current and _words(" ".join(current + [para])) > MAX_WORDS - _words(section["title"]) - 20:
            parts.append(current)
            current = current[-1:]  # one paragraph of overlap keeps context across the cut
        current.append(para)
    parts.append(current)
    return [
        {**section, "title": f"{section['title']} (part {i + 1})", "paragraphs": paras}
        for i, paras in enumerate(parts)
    ]


def _group_cost(group: list[dict]) -> float:
    words = sum(_section_words(s) for s in group)
    if words > MAX_WORDS:
        return float("inf")
    cost = UNDERSIZE_PENALTY if words < MIN_WORDS else 0.0
    for s in group[1:]:  # every section after the first means a heading inside the chunk
        cost += LEVEL_COST[s["level"]]
        if _section_words(s) < MIN_WORDS:
            cost -= SHORT_SECTION_DISCOUNT
    return cost


def segment(sections: list[dict]) -> list[list[dict]]:
    """Optimal split of the ordered sections into groups (classic O(n^2) DP)."""
    n = len(sections)
    best = [0.0] + [float("inf")] * n  # best[i] = lowest cost for sections[:i]
    back = [0] * (n + 1)
    for i in range(1, n + 1):
        for j in range(i - 1, -1, -1):
            c = _group_cost(sections[j:i])
            if c == float("inf"):
                break  # adding even more sections would only make it longer
            if best[j] + c < best[i]:
                best[i], back[i] = best[j] + c, j
    groups, i = [], n
    while i > 0:
        groups.append(sections[back[i]:i])
        i = back[i]
    return groups[::-1]


def build_chunks(sections: list[dict]) -> list[dict]:
    flat = [part for s in sections for part in _split_oversized(s)]
    chunks = []
    for idx, group in enumerate(segment(flat)):
        # Keep each section's text separately too: embed.py embeds them one by one
        # so that no part of a chunk is lost to the embedding model's token limit.
        parts = [{"title": s["title"], "text": "\n".join(s["paragraphs"])} for s in group]
        body = "\n\n".join(f"## {p['title']}\n{p['text']}" for p in parts)
        titles = [s["title"] for s in group]
        parent = group[0]["parent"]
        # Display title: breadcrumb of the top-level topic plus the sections in the chunk
        display = " | ".join(titles) if titles[0] == parent else f"{parent} > " + " | ".join(titles)
        chunks.append({
            "id": idx,
            "title": display,
            "sections": titles,
            "parent": parent,
            "text": body,
            "word_count": _words(body),
            "parts": parts,
        })
    return chunks


def save_chunks(chunks: list[dict]) -> None:
    CHUNKS_JSON.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS_JSON.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")


def load_chunks() -> list[dict]:
    return json.loads(CHUNKS_JSON.read_text(encoding="utf-8"))


if __name__ == "__main__":
    from .ingest import ingest

    chunks = build_chunks(ingest())
    save_chunks(chunks)
    print(f"{len(chunks)} chunks -> {CHUNKS_JSON}\n")
    for c in chunks:
        flag = "" if MIN_WORDS <= c["word_count"] <= MAX_WORDS else "  <-- OUT OF RANGE"
        print(f"[{c['id']:2d}] {c['word_count']:3d}w  {c['title']}{flag}")
