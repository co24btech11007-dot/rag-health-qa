"""Step 1 - Ingestion: download the PIB page and turn it into structured clean text.

Output is a list of *sections*: {"title": str, "paragraphs": [str, ...]}.
We keep the page's own headings so chunks can later be labelled with
meaningful titles such as "Pillar 1: ... (AB-PMJAY)".

How the PIB page is structured (found by inspecting the HTML):
  * The release body lives in <div id="pibReleaseBody">.
  * Section headings are short <p> elements whose text is entirely bold.
  * The heading's background colour encodes its level:
      dark navy (#153d63) -> level 1 (top-level topic, e.g. "National Health Mission")
      any other colour    -> level 2 (sub-topic, e.g. "Pillar 1: ... (AB-PMJAY)")
      no colour           -> level 3 (minor head, e.g. "Malaria")
  * Bullet points are <li> elements; a key-highlights box is a <table>.
  * Everything from the "References" heading onwards is not content.
"""
from __future__ import annotations

import re

import requests
from bs4 import BeautifulSoup, Tag

from .config import DOC_TXT, RAW_HTML, SOURCE_URL

STOP_HEADINGS = {"references"}
MAX_HEADING_WORDS = 20


def download(force: bool = False) -> str:
    """Fetch the PIB page once and cache the raw HTML on disk."""
    if RAW_HTML.exists() and not force:
        return RAW_HTML.read_text(encoding="utf-8")
    resp = requests.get(SOURCE_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    RAW_HTML.parent.mkdir(parents=True, exist_ok=True)
    RAW_HTML.write_bytes(resp.content)
    return resp.content.decode("utf-8")


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    # Fix spaces BeautifulSoup leaves before punctuation, e.g. "Mission , with"
    return re.sub(r"\s+([,.;:)])", r"\1", text)


def _is_heading(el: Tag, text: str) -> bool:
    """A heading is a short <p> whose visible text is all bold and is not a sentence."""
    if el.name != "p" or not text or len(text.split()) > MAX_HEADING_WORDS:
        return False
    if text.endswith((".", ":")):
        return False
    bold = _clean(" ".join(b.get_text(" ") for b in el.find_all(["strong", "b"])))
    return len(bold) >= 0.9 * len(text)


def _heading_level(el: Tag) -> int:
    styles = " ".join([el.get("style", "")] + [t.get("style", "") for t in el.find_all(True)]).lower()
    match = re.search(r"background-color:\s*(#[0-9a-f]{6})", styles)
    if match is None:
        return 3
    return 1 if match.group(1) == "#153d63" else 2


def parse_sections(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    body = soup.find(id="pibReleaseBody")
    if body is None:
        raise RuntimeError("Could not find #pibReleaseBody - has the PIB page layout changed?")

    # Text before the first heading is the key-highlights summary box.
    sections: list[dict] = [{"title": "Overview", "level": 1, "paragraphs": []}]
    for el in body.find_all(["p", "li", "table"]):
        # Skip elements nested inside a list item or table: the outer element already
        # contributes their text, so taking both would duplicate content.
        if el.find_parent(["li", "table"]):
            continue
        text = _clean(el.get_text(" "))
        if not text:
            continue
        if _is_heading(el, text):
            if text.lower() in STOP_HEADINGS:
                break
            sections.append({"title": text, "level": _heading_level(el), "paragraphs": []})
        elif el.name == "li":
            sections[-1]["paragraphs"].append("- " + text)
        else:
            sections[-1]["paragraphs"].append(text)

    # Record each section's top-level parent, used later as a breadcrumb in chunk titles.
    parent = "Overview"
    for s in sections:
        if s["level"] == 1:
            parent = s["title"]
        s["parent"] = parent

    # A heading with no body text of its own is dropped, not kept as an empty section.
    return [s for s in sections if s["paragraphs"]]


def save_document(sections: list[dict]) -> None:
    """Write a human-readable text version of the document (useful for checking)."""
    parts = [f"## {s['title']}\n" + "\n".join(s["paragraphs"]) for s in sections]
    DOC_TXT.parent.mkdir(parents=True, exist_ok=True)
    DOC_TXT.write_text("\n\n".join(parts), encoding="utf-8")


def ingest(force_download: bool = False) -> list[dict]:
    sections = parse_sections(download(force=force_download))
    save_document(sections)
    return sections


if __name__ == "__main__":
    secs = ingest()
    total = sum(len(" ".join(s["paragraphs"]).split()) for s in secs)
    print(f"{len(secs)} sections, {total} words -> {DOC_TXT}")
    for s in secs:
        indent = "  " * (s["level"] - 1)
        print(f"{len(' '.join(s['paragraphs']).split()):5d}  L{s['level']} {indent}{s['title']}")
