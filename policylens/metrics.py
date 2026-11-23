"""Retrieval metrics at provision level: P@5, R@5, MRR@5, nDCG@5 (+ credit assignment)."""
from __future__ import annotations
import math
import re
from difflib import SequenceMatcher

from . import config


def _words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def span_overlap(span: str, chunk_text: str) -> float:
    """Longest contiguous word match / min(len(span), len(chunk)).
    1.0 when the span is inside the chunk OR the chunk lies inside a longer span."""
    sw, cw = _words(span), _words(chunk_text)
    if not sw or not cw:
        return 0.0
    m = SequenceMatcher(None, cw, sw, autojunk=False).find_longest_match(0, len(cw), 0, len(sw))
    return m.size / min(len(sw), len(cw))


def assign_grades(ranked_chunks, relevant, provisions_by_id=None,
                  threshold=config.SPAN_CREDIT_THRESHOLD) -> list[int]:
    """Map each retrieved chunk (in rank order) to a relevance grade.

    structure chunks -> credit the annotated provision they belong to.
    fixed chunks     -> credit an annotated provision if the chunk contains (>= threshold of) its
                        supporting span.
    A provision earns credit only once; repeats get grade 0 (they still occupy a slot).
    """
    credited, grades = set(), []
    for ch in ranked_chunks:
        cands = []
        for r in relevant:
            if r.provision_id in credited:
                continue
            if ch.strategy == "structure":
                if ch.provision_id == r.provision_id:
                    cands.append((r.grade, 1.0, r.provision_id))
            else:
                span = r.span or (provisions_by_id[r.provision_id].text if provisions_by_id else "")
                ov = span_overlap(span, ch.text)
                if ov >= threshold:
                    cands.append((r.grade, ov, r.provision_id))
        if cands:
            grade, _, pid = max(cands)
            credited.add(pid)
            grades.append(grade)
        else:
            grades.append(0)
    return grades


def retrieval_metrics(grades: list[int], relevant, k: int = config.TOP_K) -> dict:
    """grades: per-rank grades (post credit assignment). relevant: annotated Relevance list."""
    g = (grades + [0] * k)[:k]
    required = [r for r in relevant if r.grade == 2]
    n_req = len(required)
    hits2 = sum(1 for x in g if x == 2)
    p = hits2 / k
    rec = hits2 / n_req if n_req else float("nan")
    rr = next((1.0 / (i + 1) for i, x in enumerate(g) if x == 2), 0.0)
    dcg = sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(g))
    ideal = sorted((r.grade for r in relevant if r.grade > 0), reverse=True)[:k]
    idcg = sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(ideal))
    ndcg = dcg / idcg if idcg > 0 else float("nan")
    return {f"P@{k}": p, f"R@{k}": rec, f"MRR@{k}": rr, f"nDCG@{k}": ndcg}