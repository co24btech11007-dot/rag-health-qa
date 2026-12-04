"""Run the whole offline pipeline: download -> clean -> chunk -> embed.

    python build_index.py            # uses the cached HTML in data/raw/
    python build_index.py --refetch  # downloads the PIB page again first
"""
import argparse

from src.chunk import build_chunks, save_chunks
from src.config import CHUNKS_JSON, EMBEDDINGS_NPY, MAX_WORDS, MIN_WORDS
from src.embed import build_index
from src.ingest import ingest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refetch", action="store_true", help="download the PIB page again")
    args = parser.parse_args()

    sections = ingest(force_download=args.refetch)
    print(f"1/3 ingest : {len(sections)} sections")

    chunks = build_chunks(sections)
    save_chunks(chunks)
    sizes = [c["word_count"] for c in chunks]
    in_range = all(MIN_WORDS <= s <= MAX_WORDS for s in sizes)
    print(f"2/3 chunk  : {len(chunks)} chunks, {min(sizes)}-{max(sizes)} words "
          f"({'all' if in_range else 'NOT all'} within {MIN_WORDS}-{MAX_WORDS}) -> {CHUNKS_JSON.name}")

    emb, _ = build_index(chunks)
    print(f"3/3 embed  : {emb.shape[0]} section vectors x {emb.shape[1]} dims -> {EMBEDDINGS_NPY.name}")


if __name__ == "__main__":
    main()
