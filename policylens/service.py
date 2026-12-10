"""Application service shared by the API and the scripts: loads data once, answers questions."""
from __future__ import annotations
import threading
from pathlib import Path

from . import config
from .pipeline import build_retrievers, load_data, load_selection, load_tau
from .rag import PolicyLensRAG, ollama_generate
from .retrievers import CrossEncoderReranker

METHODS = ("bm25", "dense", "hybrid")


class PolicyLensService:
    def __init__(self, processed=None, results=None, strategy=None, method=None, rerank=None,
                 generate_fn=None, encode_fn=None, predict_fn=None):
        processed = Path(processed or config.PROCESSED)
        results = Path(results or config.RESULTS)
        sel = load_selection(results)
        self.strategy = strategy or sel["strategy"]
        self.default_method = method or sel["method"]
        self.default_rerank = sel["rerank_adopted"] if rerank is None else bool(rerank)
        self.tau = load_tau(results)
        self.selection = sel

        _, all_chunks = load_data(processed)
        if self.strategy not in all_chunks:
            raise FileNotFoundError(
                f"chunks_{self.strategy}.jsonl not found in {processed}; run scripts/build_chunks.py")
        self.chunks = all_chunks[self.strategy]
        self.retrievers = build_retrievers(self.chunks, cache_dir=processed / "emb_cache",
                                           encode_fn=encode_fn)
        self.generate_fn = generate_fn or ollama_generate
        self._predict_fn = predict_fn
        self._reranker = None
        self._lock = threading.Lock()

    @property
    def reranker(self):
        with self._lock:                      # load the cross-encoder only when first needed
            if self._reranker is None:
                self._reranker = CrossEncoderReranker(self.chunks, predict_fn=self._predict_fn)
            return self._reranker

    def info(self) -> dict:
        return {"passages": len(self.chunks), "strategy": self.strategy, "methods": list(METHODS),
                "default_method": self.default_method, "default_rerank": self.default_rerank,
                "abstention_threshold": self.tau, "llm_model": config.LLM_MODEL,
                "selected_config": self.selection.get("config"), "disclaimer": config.DISCLAIMER}

    def ask(self, question: str, method: str | None = None, rerank: bool | None = None,
            generate: bool = True) -> dict:
        method = method or self.default_method
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        use_rerank = self.default_rerank if rerank is None else bool(rerank)
        rag = PolicyLensRAG(self.chunks, self.retrievers[method],
                            reranker=self.reranker if use_rerank else None,
                            generate_fn=self.generate_fn,
                            tau=self.tau if use_rerank else None)
        out = rag.answer(question, generate=generate)
        out.update(method=method, strategy=self.strategy)
        return out