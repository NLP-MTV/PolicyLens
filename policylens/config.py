"""Single source of truth for every setting fixed in the proposal (Table 2)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ANNOT = DATA / "annotations"
RESULTS = ROOT / "results"

# Models (used as published; no fine-tuning)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BGE_MODEL = "BAAI/bge-base-en-v1.5"          # optional supplementary experiment S1
LLM_MODEL = "qwen2.5:3b-instruct"            # Ollama tag; confirm after hardware test

# Retrieval settings (initial values; tune on the DEVELOPMENT split only)
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
DEPTH = 20          # candidates per retriever / candidates passed to the reranker
TOP_K = 5           # evaluation cutoff

# Chunking
MAX_SEQ = 256       # MiniLM truncates at 256 word pieces (incl. 2 special tokens)
CHUNK_TOKENS = 256
CHUNK_OVERLAP = 50
CONTEXT_HEADER = True   # prefix structure-aware passages with "<doc>, Section 7(d). <heading>."
SPAN_CREDIT_THRESHOLD = 0.5

# Experiment protocol
SEED = 42
SPLIT_RATIOS = {"dev": 0.6, "val": 0.2, "test": 0.2}
BOOTSTRAP_RESAMPLES = 10_000

# ---- Stage 7: RAG ----
OLLAMA_URL = "http://localhost:11434"
LLM_MAX_TOKENS = 512
LLM_NUM_CTX = 4096
ABSTAIN_PHRASE = "The available corpus does not contain enough evidence to answer this question."
DISCLAIMER = ("PolicyLens is an information-access tool, not legal advice. "
              "Always verify against the official source.")
REVIEW_SAMPLE = {"answerable": 20, "unanswerable": 10}   # human-review sample (Table: rubric)