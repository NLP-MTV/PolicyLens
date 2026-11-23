from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ANNOT = DATA / "annotations"
RESULTS = ROOT / "results"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
DEPTH = 20
TOP_K = 5

MAX_SEQ = 256       # MiniLM truncates input at 256 word pieces
CHUNK_TOKENS = 256
CHUNK_OVERLAP = 50

SEED = 42
SPLIT_RATIOS = {"dev": 0.6, "val": 0.2, "test": 0.2}
BOOTSTRAP_RESAMPLES = 10_000