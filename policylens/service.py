"""Retrieval + RAG service shared by the FastAPI app and the evaluation scripts.

It re-uses the project's own loaders/retrievers (policylens.pipeline) and the
configuration frozen on the validation split (results/selection.json), so the
deployed system is exactly the system that was evaluated.

ASSUMPTIONS about existing modules (adjust the two small adapters below if
your versions differ):
  * pipeline.load_data(dir) -> (by_id, {strategy: [chunk, ...]})
  * pipeline.build_retrievers(chunks, cache_dir=...) -> {"bm25"|"dense"|"hybrid": retriever}
  * retriever.search(query, depth) -> ranked list of (chunk_index | chunk | chunk_id, score)
    (bare indices / chunks / ids are also accepted)
  * chunks expose fields such as chunk_id, provision_id, document_id, document_title,
    section, subsection, heading, text, page_number, source_url (attribute or dict key;
    missing ones are tolerated).
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from policylens import config
from policylens.rag import (DISCLAIMER, OllamaGenerator, Passage, answer_from_passages)

RERANK_MODEL = os.environ.get("POLICYLENS_RERANKER", config.RERANK_MODEL)
METHODS = ("bm25", "dense", "hybrid")


# ---------------------------------------------------------------- adapters
def _get(obj, names, default=""):
    for n in names:
        if isinstance(obj, dict):
            if obj.get(n) is not None:
                return obj[n]
        else:
            v = getattr(obj, n, None)
            if v is not None:
                return v
    return default


def _fields(chunk) -> dict:
    """Any chunk representation (dict, dataclass, namedtuple, plain object) as a dict."""
    if isinstance(chunk, dict):
        return chunk
    if dataclasses.is_dataclass(chunk) and not isinstance(chunk, type):
        return dataclasses.asdict(chunk)
    if hasattr(chunk, "_asdict"):
        return dict(chunk._asdict())
    if hasattr(chunk, "__dict__"):
        return dict(vars(chunk))
    if hasattr(chunk, "__slots__"):
        return {k: getattr(chunk, k, None) for k in chunk.__slots__}
    return {}


def _pick(f: dict, exact, contains=()):
    low = {str(k).lower(): v for k, v in f.items()}
    for n in exact:
        if low.get(n) not in (None, ""):
            return low[n]
    for k, v in low.items():
        if v not in (None, "") and any(c in k for c in contains):
            return v
    return ""


def derive_title(label: str) -> str:
    """'<doc title>, Section 7(d)' / '<doc title> (chunk 3)' -> '<doc title>'."""
    t = re.sub(r"\s*\(chunk \d+\)\s*$", "", label or "")
    return re.sub(r",\s*(?:Section|Sec\.)\s+\d.*$", "", t, flags=re.I).strip()


def derive_section(label: str, provision_id: str) -> str:
    """Section token such as '7(d)' from the label, else from ids like RA6713_SEC7_D."""
    m = re.search(r"(?:section|sec\.)\s+(\d+[a-z]?(?:\([a-z0-9]+\))*)", label or "", re.I)
    if m:
        return m.group(1)
    parts = (provision_id or "").split("_")
    for i, part in enumerate(parts):
        n = re.fullmatch(r"SEC(\d+[A-Z]?)", part, re.I)
        if n:
            subs = []
            for q in parts[i + 1:]:
                if not re.fullmatch(r"[A-Za-z0-9]", q):
                    break
                subs.append(q.lower())
            return n.group(1) + "".join(f"({x})" for x in subs)
    return ""


def chunk_to_passage(chunk, rank: int, score: Optional[float] = None) -> Passage:
    f = _fields(chunk)
    text = _pick(f, ["text", "content", "chunk_text", "body", "passage", "page_content"],
                 ["text", "content", "body"])
    if not text:   # last resort: the longest string field
        strs = [v for v in f.values() if isinstance(v, str)]
        text = max(strs, key=len) if strs else ""
    if not str(text).strip():
        raise ValueError(
            f"Could not find the text of a {type(chunk).__name__} chunk. Fields seen: {list(f)}. "
            "Run scripts/inspect_chunks.py and add the right field name to chunk_to_passage().")
    page = _pick(f, ["page_number", "page", "page_no", "start_page"])
    try:
        page = int(page) if page != "" else None
    except (TypeError, ValueError):
        page = None
    label = str(_pick(f, ["label"]))
    pid = str(_pick(f, ["provision_id", "prov_id", "parent_id"]))
    title = _pick(f, ["document_title", "doc_title", "title", "document_name"], ["title"]) or derive_title(label)
    section = _pick(f, ["section", "section_label", "section_id", "article"]) or derive_section(label, pid)
    return Passage(
        rank=rank,
        chunk_id=str(_pick(f, ["chunk_id", "id", "uid"])),
        provision_id=pid,
        document_id=str(_pick(f, ["document_id", "doc_id"])),
        document_title=str(title),
        label=label,
        section=str(section),
        subsection=str(_pick(f, ["subsection", "sub_section"])),
        heading=str(_pick(f, ["heading", "section_title", "header"])),
        text=str(text),
        page=page,
        source_url=str(_pick(f, ["source_url", "url", "link"])),
        score=score)


def hits_to_passages(hits, chunks) -> list[Passage]:
    """Normalize whatever search() returns into Passage objects (ranked, 1-based)."""
    id_map = {str(_get(c, ["chunk_id", "id"])): c for c in chunks}
    out = []
    for h in hits:
        x, score = h, None
        if hasattr(h, "idx") and hasattr(h, "score"):          # Hit(idx=..., score=...)
            x, score = h.idx, h.score
        elif isinstance(h, (tuple, list)) and len(h) >= 2:
            x, score = h[0], h[1]
        elif isinstance(h, dict) and "text" not in h and "score" in h:
            x = next(h[k] for k in ("chunk", "index", "idx", "chunk_id", "id") if k in h)
            score = h["score"]
        if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
            chunk = chunks[int(x)]
        elif isinstance(x, str):
            chunk = id_map[x]
        else:
            chunk = x
        out.append(chunk_to_passage(chunk, len(out) + 1, None if score is None else float(score)))
    return out


def dedupe(passages: list[Passage]) -> list[Passage]:
    """Keep the best-ranked passage per provision (credit-once rule from Section 2.5)."""
    seen, out = set(), []
    for p in passages:
        # never collapse passages that simply lack ids: fall back to the text itself
        key = p.provision_id or p.chunk_id or hash(p.text)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    for i, p in enumerate(out, 1):
        p.rank = i
    return out


# ----------------------------------------------------------------- service
class PolicyLensService:
    def __init__(self, processed: Optional[str] = None, results: Optional[str] = None,
                 method: Optional[str] = None, strategy: Optional[str] = None,
                 rerank: Optional[bool] = None, generator="default"):
        from policylens.pipeline import build_retrievers, load_data   # heavy imports, lazy

        self.processed = Path(processed or config.PROCESSED)
        self.results = Path(results or config.RESULTS)

        sel = self._read_json(self.results / "selection.json") or {}
        cfg = sel.get("config", "")                       # e.g. "E5:dense/fixed"
        sel_method, sel_strat = (cfg.split(":")[1].split("/") if ":" in cfg else ("hybrid", "structure"))
        self.method = method or os.environ.get("POLICYLENS_METHOD") or sel_method
        self.strategy = strategy or os.environ.get("POLICYLENS_STRATEGY") or sel_strat
        self.selected_config = cfg or None

        abst = self._read_json(self.results / "abstention.json") or {}
        self.tau: Optional[float] = abst.get("tau")
        env_rr = os.environ.get("POLICYLENS_RERANK")
        self.rerank_default = rerank if rerank is not None else (
            env_rr not in ("0", "false", "False") if env_rr is not None else True)

        _, all_chunks = load_data(str(self.processed))
        if self.strategy not in all_chunks:
            raise RuntimeError(f"No '{self.strategy}' chunks found in {self.processed}")
        self.chunks = all_chunks[self.strategy]
        self.retrievers = build_retrievers(self.chunks, cache_dir=self.processed / "emb_cache")

        self.generator = OllamaGenerator() if generator == "default" else generator
        self._ce = None
        self._lock = threading.Lock()

    @staticmethod
    def _read_json(p: Path):
        return json.loads(p.read_text()) if p.exists() else None

    # -- reranker -----------------------------------------------------------
    def _reranker(self):
        with self._lock:
            if self._ce is None:
                from sentence_transformers import CrossEncoder
                self._ce = CrossEncoder(RERANK_MODEL, max_length=512)
            return self._ce

    def info(self) -> dict:
        gen_ok = bool(self.generator and getattr(self.generator, "available", lambda: False)())
        return {"method": self.method, "strategy": self.strategy, "selected_config": self.selected_config,
                "methods": list(METHODS), "rerank_default": self.rerank_default, "tau": self.tau,
                "n_chunks": len(self.chunks), "generator": getattr(self.generator, "model", None),
                "generator_available": gen_ok, "reranker": RERANK_MODEL, "disclaimer": DISCLAIMER}

    # -- retrieval ------------------------------------------------------------
    def retrieve(self, question: str, method: Optional[str] = None,
                 rerank: Optional[bool] = None, k: int = 5) -> dict:
        method = method or self.method
        if method not in self.retrievers:
            raise ValueError(f"Unknown method '{method}'. Choose from {list(self.retrievers)}")
        rerank = self.rerank_default if rerank is None else rerank

        t0 = time.perf_counter()
        hits = self.retrievers[method].search(question, config.DEPTH)
        passages = hits_to_passages(hits, self.chunks)
        retrieve_ms = (time.perf_counter() - t0) * 1000

        rerank_ms = 0.0
        if rerank and passages:
            t1 = time.perf_counter()
            pairs = [(question, f"{p.document_title} {p.section_label} {p.heading}. {p.text}") for p in passages]
            scores = self._reranker().predict(pairs)
            for p, s in zip(passages, scores):
                p.rerank_score = float(s)
            passages.sort(key=lambda p: p.rerank_score, reverse=True)
            rerank_ms = (time.perf_counter() - t1) * 1000

        passages = dedupe(passages)[:k]
        return {"passages": passages, "method": method, "rerank": bool(rerank),
                "timings": {"retrieve_ms": round(retrieve_ms, 1), "rerank_ms": round(rerank_ms, 1)}}

    def top_score(self, question: str, method: Optional[str] = None) -> Optional[float]:
        """Top reranked score (used to tune/apply the abstention threshold)."""
        r = self.retrieve(question, method=method, rerank=True, k=1)
        return r["passages"][0].rerank_score if r["passages"] else None

    # -- full RAG -------------------------------------------------------------
    def ask(self, question: str, method: Optional[str] = None, rerank: Optional[bool] = None,
            k: int = 5, generate: bool = True) -> dict:
        t0 = time.perf_counter()
        r = self.retrieve(question, method=method, rerank=rerank, k=k)
        gen = self.generator if generate else None
        out = answer_from_passages(question, r["passages"], gen, tau=self.tau, rerank_used=r["rerank"])
        gen_ms = out.pop("generation_ms")
        timings = {**r["timings"], "generate_ms": gen_ms,
                   "total_ms": round((time.perf_counter() - t0) * 1000, 1)}
        return {"question": question, "method": r["method"], "strategy": self.strategy,
                "rerank": r["rerank"], "tau": self.tau, **out,
                "passages": [p.to_dict() for p in r["passages"]],
                "timings": timings, "disclaimer": DISCLAIMER}