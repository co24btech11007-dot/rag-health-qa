"""Central paths and settings, so every module agrees on where data lives."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_HTML = DATA_DIR / "raw" / "pib_2269699.html"
DOC_TXT = DATA_DIR / "processed" / "document.txt"
CHUNKS_JSON = DATA_DIR / "processed" / "chunks.json"
EMBEDDINGS_NPY = DATA_DIR / "index" / "embeddings.npy"

SOURCE_URL = "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&reg=48&lang=2"

# Chunking limits required by the assignment
MIN_WORDS = 200
MAX_WORDS = 500
