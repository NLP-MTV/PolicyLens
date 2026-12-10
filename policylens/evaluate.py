"""Run retrievers over annotated questions and collect per-question metrics + latency."""
from __future__ import annotations
import time
from typing import Callable

import pandas as pd

from . import config
from .metrics import assign_grades, retrieval_metrics
from .retrievers import CrossEncoderReranker, Hit


def answerable(questions):
    return [q for q in questions if q.answerable and q.relevant]


def evaluate(name: str, search_fn: Callable[[str], list[Hit]], chunks, questions,
             provisions_by_id=None, reranker: CrossEncoderReranker | None = None,
             k: int = config.TOP_K) -> pd.DataFrame:
    """search_fn(query) -> candidates (depth 20). If reranker is given, candidates are reranked."""
    rows = []
    for q in answerable(questions):
        t0 = time.perf_counter()
        cands = search_fn(q.text)
        t1 = time.perf_counter()
        if reranker is not None:
            top = reranker.rerank(q.text, cands, top_k=k)
            t2 = time.perf_counter()
        else:
            top, t2 = cands[:k], t1
        grades = assign_grades([chunks[h.idx] for h in top], q.relevant, provisions_by_id)
        row = {"config": name, "question_id": q.question_id, "category": q.category,
               "split": q.split, "retrieve_ms": (t1 - t0) * 1000, "rerank_ms": (t2 - t1) * 1000}
        row.update(retrieval_metrics(grades, q.relevant, k))
        rows.append(row)
    return pd.DataFrame(rows)


METRICS = [f"P@{config.TOP_K}", f"R@{config.TOP_K}", f"MRR@{config.TOP_K}", f"nDCG@{config.TOP_K}"]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean per config with 95% bootstrap CI for each metric, plus mean latency."""
    from .stats import bootstrap_ci
    out = []
    for cfg, g in df.groupby("config", sort=False):
        row = {"config": cfg, "n": len(g)}
        for m in METRICS:
            mean, lo, hi = bootstrap_ci(g[m].tolist())
            row[m] = round(mean, 4)
            row[m + " CI"] = f"[{lo:.3f}, {hi:.3f}]"
        row["retrieve_ms"] = round(g["retrieve_ms"].mean(), 2)
        row["rerank_ms"] = round(g["rerank_ms"].mean(), 2)
        out.append(row)
    return pd.DataFrame(out)


def first_relevant_rank(grades):
    """1-based rank of the first directly relevant (grade 2) result, or None."""
    return next((i + 1 for i, g in enumerate(grades) if g == 2), None)