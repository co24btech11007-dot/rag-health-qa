"""Central paths and settings, so every module agrees on where data lives."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_HTML = DATA_DIR / "raw" / "pib_2269699.html"
DOC_TXT = DATA_DIR / "processed" / "document.txt"
CHUNKS_JSON = DATA_DIR / "processed" / "chunks.json"
EMBEDDINGS_NPY = DATA_DIR / "index" / "embeddings.npy"
VECTOR_IDS_NPY = DATA_DIR / "index" / "vector_chunk_ids.npy"
INDEX_META_JSON = DATA_DIR / "index" / "index_meta.json"

# Embedding model: small (33M params, 384-dim), runs on CPU, strong on retrieval benchmarks.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# BGE models expect this instruction in front of *queries* (not passages) for retrieval.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Retrieval
# 5 rather than 4: list-style questions ("the four pillars") need several chunks; the
# Pillar 3 chunk ranked 5th for that question. 5 chunks are still only ~1,500 words.
TOP_K = 5
# If even the best chunk scores below this cosine similarity, the question is treated
# as not covered by the document and the LLM is not called. Tuned with
# scripts/eval_retrieval.py: clearly off-topic questions top out at ~0.56, the
# weakest in-scope question scores ~0.60. Near-domain questions (e.g. "US
# healthcare") score higher and are left to the grounded prompt to refuse.
MIN_SCORE = 0.57

# Generation (values can be overridden in .env)
ENV_FILE = ROOT / ".env"
# gemini-2.5-flash is closed to new API users; 3.5-flash-lite is fast (~3 s) and free-tier.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
TEMPERATURE = 0.0  # deterministic, no creative rewording of facts

SOURCE_URL = "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&reg=48&lang=2"

# Chunking limits required by the assignment
MIN_WORDS = 200
MAX_WORDS = 500
