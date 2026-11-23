"""Stage 4 + 6: BM25, Sentence-BERT dense retrieval, RRF hybrid, cross-encoder reranker.
All retrievers share one interface: search(query, k) -> list[Hit] sorted by decreasing score."""
from __future__ import annotations
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from . import config
from .preprocess import tokenize


@dataclass
class Hit:
    idx: int          # index into the chunk list
    score: float


# ------------------------------------------------------------------ BM25
class _FallbackBM25:
    """Okapi BM25 identical to rank_bm25.BM25Okapi (incl. its negative-IDF floor)."""
    def __init__(self, corpus, k1=1.5, b=0.75, epsilon=0.25):
        self.k1, self.b = k1, b
        self.freqs = []
        df = {}
        total = 0
        for doc in corpus:
            f = {}
            for t in doc:
                f[t] = f.get(t, 0) + 1
            self.freqs.append(f)
            total += len(doc)
            for t in f:
                df[t] = df.get(t, 0) + 1
        self.n = len(corpus)
        self.lens = [len(d) for d in corpus]
        self.avgdl = total / max(1, self.n)
        idf, neg, s = {}, [], 0.0
        for t, n_t in df.items():
            v = math.log(self.n - n_t + 0.5) - math.log(n_t + 0.5)
            idf[t] = v
            s += v
            if v < 0:
                neg.append(t)
        avg = s / max(1, len(idf))
        for t in neg:
            idf[t] = epsilon * avg
        self.idf = idf

    def get_scores(self, query):
        scores = np.zeros(self.n)
        for q in query:
            idf = self.idf.get(q)
            if idf is None:
                continue
            for i, f in enumerate(self.freqs):
                tf = f.get(q, 0)
                if tf:
                    scores[i] += idf * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl))
        return scores


def _make_bm25(tokens, k1, b):
    try:
        from rank_bm25 import BM25Okapi
        return BM25Okapi(tokens, k1=k1, b=b)
    except ImportError:
        return _FallbackBM25(tokens, k1=k1, b=b)


def _top_k(scores: np.ndarray, k: int) -> list[Hit]:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [Hit(int(i), float(scores[i])) for i in idx]


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks, k1=config.BM25_K1, b=config.BM25_B):
        self.chunks = chunks
        self.bm25 = _make_bm25([tokenize(c.index_text) for c in chunks], k1, b)

    def search(self, query: str, k: int = config.DEPTH) -> list[Hit]:
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=float)
        return [h for h in _top_k(scores, k) if h.score > 0]


# ------------------------------------------------------------------ Dense (Sentence-BERT)
class DenseRetriever:
    name = "dense"

    def __init__(self, chunks, model_name=config.EMBED_MODEL, encode_fn=None,
                 cache_dir: Path | None = None, batch_size: int = 32):
        """encode_fn(list[str]) -> ndarray lets tests/other models plug in without downloads."""
        self.chunks, self.model_name = chunks, model_name
        if encode_fn is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
            model.max_seq_length = config.MAX_SEQ
            encode_fn = lambda texts: model.encode(
                texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        self._encode = encode_fn
        self.emb = self._load_or_build(cache_dir)

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)

    def _load_or_build(self, cache_dir):
        texts = [c.index_text for c in self.chunks]
        path = None
        if cache_dir:
            key = hashlib.sha1((self.model_name + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:16]
            path = Path(cache_dir) / f"emb_{key}.npy"
            if path.exists():
                return np.load(path)
        emb = self._norm(self._encode(texts))
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
        return emb

    def search(self, query: str, k: int = config.DEPTH) -> list[Hit]:
        q = self._norm(self._encode([query]))[0]
        return _top_k(self.emb @ q, k)          # cosine similarity (both sides unit-normalized)


# ------------------------------------------------------------------ Hybrid (RRF)
def rrf_fuse(rankings: list[list[Hit]], k: int = config.RRF_K) -> list[Hit]:
    """RRF(p) = sum_r 1 / (k + rank_r(p)), ranks start at 1; absent passages add nothing."""
    score, best_rank = {}, {}
    for ranking in rankings:
        for rank, h in enumerate(ranking, start=1):
            score[h.idx] = score.get(h.idx, 0.0) + 1.0 / (k + rank)
            best_rank[h.idx] = min(best_rank.get(h.idx, rank), rank)
    order = sorted(score, key=lambda i: (-score[i], best_rank[i], i))
    return [Hit(i, score[i]) for i in order]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, rrf_k=config.RRF_K,
                 depth=config.DEPTH):
        self.bm25, self.dense, self.rrf_k, self.depth = bm25, dense, rrf_k, depth
        self.chunks = bm25.chunks

    def search(self, query: str, k: int = config.DEPTH) -> list[Hit]:
        fused = rrf_fuse([self.bm25.search(query, self.depth),
                          self.dense.search(query, self.depth)], self.rrf_k)
        return fused[:k]


# ------------------------------------------------------------------ Cross-encoder reranker
class CrossEncoderReranker:
    def __init__(self, chunks, model_name=config.RERANK_MODEL, predict_fn=None):
        """predict_fn(list[(query, passage)]) -> scores allows offline testing."""
        self.chunks = chunks
        if predict_fn is None:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(model_name, max_length=512)
            predict_fn = lambda pairs: model.predict(pairs, show_progress_bar=False)
        self._predict = predict_fn

    def rerank(self, query: str, hits: list[Hit], top_k: int = config.TOP_K) -> list[Hit]:
        if not hits:
            return []
        pairs = [(query, self.chunks[h.idx].index_text) for h in hits]
        scores = np.asarray(self._predict(pairs), dtype=float)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [Hit(hits[i].idx, float(scores[i])) for i in order]