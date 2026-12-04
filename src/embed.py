"""Step 3 - Embeddings: turn the chunks into vectors and store the index on disk.

Multi-vector chunks
-------------------
bge-small reads at most 512 tokens, and some 200-500 word chunks are longer
than that (numbers and scheme names tokenise into many pieces), so embedding a
whole chunk would silently drop its tail. Instead we embed every *section* of a
chunk separately (each one fits) and keep a mapping vector -> chunk.
search.py scores a chunk by the best-matching of its section vectors (max-sim),
while the LLM still receives the full chunk as context.

Storage (deliberately simple; ~40 vectors in total):
  data/processed/chunks.json      chunk text + metadata (chunk id = list index)
  data/index/embeddings.npy       float32 (n_vectors, 384), L2-normalised
  data/index/vector_chunk_ids.npy int32 (n_vectors,): which chunk each row belongs to
  data/index/index_meta.json      model name, sizes and a hash of the chunks, so a
                                  stale index is detected and rebuilt

Because every vector has length 1, cosine similarity = dot product, so search
is one matrix-vector multiply. A vector DB (FAISS, Chroma) would add a
dependency without benefit at this scale.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import (EMBED_MODEL, EMBEDDINGS_NPY, INDEX_META_JSON, QUERY_INSTRUCTION,
                     VECTOR_IDS_NPY)


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the model once per process (first run downloads ~130 MB to the HF cache)."""
    return SentenceTransformer(EMBED_MODEL)


def passage_texts(chunk: dict) -> list[str]:
    """The texts embedded for one chunk: one per section, each prefixed with a breadcrumb.

    The breadcrumb ("National Health Mission > Malaria") gives short sections
    the context of the topic they belong to.
    """
    return [f"{chunk['parent']} > {p['title']}\n\n{p['text']}"
            if p["title"] != chunk["parent"] else f"{p['title']}\n\n{p['text']}"
            for p in chunk["parts"]]


def embed_passages(texts: list[str]) -> np.ndarray:
    vecs = get_model().encode(texts, normalize_embeddings=True, batch_size=16,
                              show_progress_bar=False)
    return vecs.astype(np.float32)


def embed_query(question: str) -> np.ndarray:
    vec = get_model().encode(QUERY_INSTRUCTION + question, normalize_embeddings=True)
    return vec.astype(np.float32)


def _chunks_hash(chunks: list[dict]) -> str:
    joined = "\x1e".join(t for c in chunks for t in passage_texts(c))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def build_index(chunks: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    texts, owner = [], []
    for c in chunks:
        for t in passage_texts(c):
            texts.append(t)
            owner.append(c["id"])
    emb = embed_passages(texts)
    ids = np.asarray(owner, dtype=np.int32)

    EMBEDDINGS_NPY.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_NPY, emb)
    np.save(VECTOR_IDS_NPY, ids)
    INDEX_META_JSON.write_text(json.dumps({
        "model": EMBED_MODEL,
        "n_chunks": len(chunks),
        "n_vectors": int(emb.shape[0]),
        "dim": int(emb.shape[1]),
        "chunks_sha256": _chunks_hash(chunks),
    }, indent=2), encoding="utf-8")
    return emb, ids


def load_index(chunks: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Load (embeddings, vector->chunk ids) from disk, rebuilding if missing or stale."""
    if EMBEDDINGS_NPY.exists() and VECTOR_IDS_NPY.exists() and INDEX_META_JSON.exists():
        meta = json.loads(INDEX_META_JSON.read_text(encoding="utf-8"))
        if meta.get("model") == EMBED_MODEL and meta.get("chunks_sha256") == _chunks_hash(chunks):
            return np.load(EMBEDDINGS_NPY), np.load(VECTOR_IDS_NPY)
    return build_index(chunks)


if __name__ == "__main__":
    from .chunk import load_chunks

    chunks = load_chunks()
    emb, ids = build_index(chunks)
    norms = np.linalg.norm(emb, axis=1)
    print(f"Embedded {len(chunks)} chunks as {emb.shape[0]} section vectors with {EMBED_MODEL}")
    print(f"shape={emb.shape} dtype={emb.dtype} norms min/max={norms.min():.4f}/{norms.max():.4f}")

    tok, limit = get_model().tokenizer, get_model().max_seq_length
    lengths = [len(tok(t)["input_ids"]) for c in chunks for t in passage_texts(c)]
    over = sum(n > limit for n in lengths)
    print(f"longest embedded text: {max(lengths)} tokens (limit {limit}); truncated: {over}")
