"""Offline tests: no model downloads needed (stub encoder / reranker are injected)."""
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from policylens.chunking import fixed_chunks, structure_chunks, split_to_budget
from policylens.evaluate import evaluate
from policylens.ingest import build_fulltext, extract, remove_repeated_lines
from policylens.metrics import assign_grades, retrieval_metrics
from policylens.preprocess import tokenize
from policylens.retrievers import (BM25Retriever, CrossEncoderReranker, DenseRetriever, Hit,
                                   HybridRetriever, rrf_fuse)
from policylens.schemas import Document, Relevance, load_questions
from policylens.segment import segment_document
from policylens.stats import bootstrap_ci, holm

SAMPLE = ROOT / "data" / "sample"
DOC = Document(document_id="SAMPLE1", title="Sample Act No. 1", source_url="https://example.org")


def _corpus():
    pages, _, has_pages = extract(SAMPLE / "raw" / "SAMPLE_ACT.txt")
    text, offsets = build_fulltext(remove_repeated_lines(pages), has_pages)
    return text, segment_document(DOC, text, offsets)


def stub_encode(texts):
    """Hashed bag-of-words embedding: deterministic, offline, good enough to test plumbing."""
    out = np.zeros((len(texts), 512), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in tokenize(t):
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 512] += 1
    return out


def test_tokenizer_keeps_legal_ids_and_negations():
    t = tokenize("Under R.A. No. 6713, Section 7(d) says an official shall NOT accept gifts")
    assert "ra6713" in t and "7(d)" in t and "not" in t and "shall" in t
    assert "the" not in tokenize("the official")


def test_segmentation_finds_sections_and_subsections():
    _, provs = _corpus()
    ids = [p.provision_id for p in provs]
    assert "SAMPLE1_SEC1" in ids and "SAMPLE1_SEC3" in ids and "SAMPLE1_SEC4" in ids
    assert {"SAMPLE1_SEC2_A", "SAMPLE1_SEC2_B", "SAMPLE1_SEC2_C"} <= set(ids)
    assert "SAMPLE1_SEC2" in ids                       # preamble of Section 2
    b = next(p for p in provs if p.provision_id == "SAMPLE1_SEC2_B")
    assert b.subsection == "2(b)" and b.heading == "Acceptance of presents"
    assert "apply even when" in b.text                 # line-start cross-reference stayed in the text
    assert len(ids) == len(set(ids))


def test_structure_and_fixed_chunking():
    text, provs = _corpus()
    sc = structure_chunks(provs)
    assert len(sc) == len(provs) and sc[0].index_text.startswith("Sample Act No. 1")
    long = split_to_budget("This is a sentence. " * 100, budget=40)
    assert len(long) > 1
    fc = fixed_chunks([DOC], {"SAMPLE1": text}, size=40, overlap=10)
    assert len(fc) > 1 and all(c.strategy == "fixed" for c in fc)
    assert fc[0].text == text[fc[0].char_start:fc[0].char_end]


def test_bm25_dense_hybrid_and_rrf():
    _, provs = _corpus()
    chunks = structure_chunks(provs)
    bm25 = BM25Retriever(chunks)
    top = bm25.search("accept a present from a regulated business", 3)
    assert chunks[top[0].idx].provision_id == "SAMPLE1_SEC2_B"
    dense = DenseRetriever(chunks, encode_fn=stub_encode)
    hyb = HybridRetriever(bm25, dense)
    assert chunks[hyb.search("sworn statement of assets", 1)[0].idx].provision_id == "SAMPLE1_SEC4"
    fused = rrf_fuse([[Hit(1, 0), Hit(2, 0)], [Hit(2, 0), Hit(3, 0)]], k=60)
    assert fused[0].idx == 2 and abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-9


def test_metrics_and_credit():
    rel = [Relevance("A", 2), Relevance("B", 2), Relevance("C", 1)]
    m = retrieval_metrics([2, 0, 2, 0, 0], rel)
    assert m["P@5"] == 0.4 and m["R@5"] == 1.0 and m["MRR@5"] == 1.0
    assert 0 < m["nDCG@5"] <= 1
    assert retrieval_metrics([0] * 5, rel)["MRR@5"] == 0.0


def test_fixed_chunk_credit_by_span_and_dedupe():
    text, provs = _corpus()
    by_id = {p.provision_id: p for p in provs}
    fc = fixed_chunks([DOC], {"SAMPLE1": text}, size=60, overlap=20)
    span = by_id["SAMPLE1_SEC4"].text
    rel = [Relevance("SAMPLE1_SEC4", 2, span)]
    containing = [c for c in fc if span[:40] in c.text]
    assert containing
    grades = assign_grades([containing[0], containing[0]], rel, by_id)
    assert grades == [2, 0]                            # duplicate credit only once


def test_end_to_end_evaluation_and_rerank():
    _, provs = _corpus()
    by_id = {p.provision_id: p for p in provs}
    chunks = structure_chunks(provs)
    qs = load_questions(SAMPLE / "questions.jsonl")
    bm25 = BM25Retriever(chunks)
    df = evaluate("E1", lambda q: bm25.search(q, 20), chunks, qs, by_id)
    assert len(df) == 4                                # unanswerable question excluded
    assert df.loc[df.question_id == "Q1", "MRR@5"].iloc[0] == 1.0
    rr = CrossEncoderReranker(chunks, predict_fn=lambda pairs: [len(set(q.split()) & set(p.split())) for q, p in pairs])
    df2 = evaluate("E7", lambda q: bm25.search(q, 20), chunks, qs, by_id, reranker=rr)
    assert len(df2) == 4 and (df2["rerank_ms"] >= 0).all()


def test_stats():
    mean, lo, hi = bootstrap_ci([0.2, 0.4, 0.6, 0.8], n_resamples=500)
    assert lo <= mean <= hi
    adj = holm([0.01, 0.04, 0.03])
    assert adj[0] == 0.03 and max(adj) <= 1.0


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))