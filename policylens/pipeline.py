"""Helpers shared by the experiment scripts and (later) the API."""
from __future__ import annotations
from pathlib import Path

from . import config
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from .schemas import load_chunks, load_provisions


def load_data(processed: Path):
    processed = Path(processed)
    provisions = load_provisions(processed / "provisions.jsonl")
    by_id = {p.provision_id: p for p in provisions}
    chunks = {s: load_chunks(processed / f"chunks_{s}.jsonl") for s in ("structure", "fixed")
              if (processed / f"chunks_{s}.jsonl").exists()}
    return by_id, chunks


def build_retrievers(chunks, cache_dir=None, encode_fn=None, model_name=config.EMBED_MODEL,
                     k1=config.BM25_K1, b=config.BM25_B, rrf_k=config.RRF_K, dense=None):
    """Return {'bm25':..., 'dense':..., 'hybrid':...}. Pass `dense` to reuse embeddings."""
    bm25 = BM25Retriever(chunks, k1=k1, b=b)
    dense = dense or DenseRetriever(chunks, model_name=model_name, encode_fn=encode_fn,
                                    cache_dir=cache_dir)
    hybrid = HybridRetriever(bm25, dense, rrf_k=rrf_k)
    return {"bm25": bm25, "dense": dense, "hybrid": hybrid}