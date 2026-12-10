"""Offline tests for Stage 7-9 additions (stub encoder / reranker / LLM; no downloads)."""
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_pipeline import DOC, _corpus, stub_encode                        # noqa: E402
from policylens import config                                              # noqa: E402
from policylens.answer_eval import (abstention_metrics, best_threshold,    # noqa: E402
                                    summarize_review)
from policylens.chunking import structure_chunks                           # noqa: E402
from policylens.evaluate import first_relevant_rank                        # noqa: E402
from policylens.pipeline import load_selection, load_tau                   # noqa: E402
from policylens.rag import (PolicyLensRAG, build_prompt, is_abstention,    # noqa: E402
                            unsupported_citations)
from policylens.retrievers import BM25Retriever, CrossEncoderReranker      # noqa: E402
from policylens.schemas import write_jsonl                                 # noqa: E402
from policylens.service import PolicyLensService                           # noqa: E402

_overlap = lambda q, p: len(set(q.lower().split()) & set(p.lower().split()))
predict = lambda pairs: [_overlap(q, p) for q, p in pairs]


def _rag(gen, tau=None, rerank=True):
    _, provs = _corpus()
    chunks = structure_chunks(provs)
    rr = CrossEncoderReranker(chunks, predict_fn=predict) if rerank else None
    return PolicyLensRAG(chunks, BM25Retriever(chunks), rr, generate_fn=gen, tau=tau)


def test_prompt_contains_question_context_and_abstain_sentence():
    r = _rag(lambda p: "x", rerank=False).answer("accept a present?", generate=False)
    prompt = build_prompt("accept a present?", r["sources"])
    assert "accept a present?" in prompt and r["sources"][0]["label"] in prompt
    assert config.ABSTAIN_PHRASE in prompt and "ONLY" in prompt


def test_answer_with_sources_and_citation_check():
    gen = lambda p: "Under Sample Act No. 1, Section 2(b), gifts are prohibited. See also Section 9."
    r = _rag(gen).answer("Can an official accept a present from a regulated business?")
    assert not r["abstained"] and r["answer"].startswith("Under")
    assert r["sources"][0]["provision_id"] == "SAMPLE1_SEC2_B"
    assert r["unsupported_citations"] == ["9"]          # Section 9 was never retrieved
    assert {"retrieve_ms", "rerank_ms", "generate_ms"} <= set(r["timings_ms"])


def test_threshold_abstains_without_calling_llm():
    def boom(prompt):
        raise AssertionError("LLM must not be called below tau")
    r = _rag(boom, tau=999.0).answer("accept a present from a regulated business")
    assert r["abstained"] and r["abstain_reason"] == "score_below_threshold"
    assert r["answer"] == config.ABSTAIN_PHRASE and r["sources"]     # closest provisions still shown


def test_model_abstention_detected_and_llm_error_handled():
    r = _rag(lambda p: config.ABSTAIN_PHRASE, rerank=False).answer("accept a present")
    assert r["abstained"] and r["abstain_reason"] == "model_abstained"
    assert is_abstention("Sorry: the corpus does not contain enough evidence.")

    def fail(prompt):
        raise RuntimeError("Cannot reach Ollama")
    r = _rag(fail, rerank=False).answer("accept a present")
    assert r["answer"] is None and "Ollama" in r["error"] and r["sources"]


def test_retrieval_only_mode():
    r = _rag(lambda p: 1 / 0).answer("accept a present", generate=False)
    assert r["answer"] is None and r["sources"] and not r["abstained"]


def test_unsupported_citation_helper():
    src = [{"label": "Sample Act No. 1, Section 2(b)"}]
    assert unsupported_citations("See Section 2(b).", src) == []
    assert unsupported_citations("See Section 2(c) and Section 4.", src) == ["2(c)", "4"]


def test_threshold_tuning_and_metrics():
    scores, labels = [5.0, 4.0, 3.5, -1.0, -2.0], [1, 1, 1, 0, 0]
    tau = best_threshold(scores, labels)
    assert -1.0 < tau <= 3.5
    m = abstention_metrics(scores, labels, tau)
    assert m["f1_answerable"] == 1.0 and m["unanswerable_abstain_rate"] == 1.0


def test_first_relevant_rank():
    assert first_relevant_rank([0, 1, 2, 2]) == 3 and first_relevant_rank([0, 1]) is None


def test_review_summary():
    df = pd.DataFrame([
        dict(question_id="Q1", reviewer="A", answerable=True, abstained=False, unsupported_citations="",
             factual_correctness_0_2=2, completeness_0_2=1, claims_total=4, claims_supported=3,
             citations_total=2, citations_correct=2, abstention_correct_0_1=""),
        dict(question_id="Q2", reviewer="A", answerable=False, abstained=True, unsupported_citations="",
             factual_correctness_0_2="", completeness_0_2="", claims_total="", claims_supported="",
             citations_total="", citations_correct="", abstention_correct_0_1=1)])
    s = summarize_review(df)
    assert s["faithfulness"] == 0.75 and s["citation_correctness"] == 1.0
    assert s["unanswerable_abstain_rate"] == 1.0 and s["false_abstain_rate"] == 0.0


def test_service_end_to_end_with_stubs():
    _, provs = _corpus()
    with tempfile.TemporaryDirectory() as tmp:
        proc, res = Path(tmp) / "processed", Path(tmp) / "results"
        res.mkdir(parents=True)
        write_jsonl(proc / "provisions.jsonl", provs)
        write_jsonl(proc / "chunks_structure.jsonl", structure_chunks(provs))
        (res / "selection.json").write_text('{"config": "E3:hybrid/structure", "rerank_adopted": true}')
        (res / "abstention.json").write_text('{"tau": 0.5}')
        assert load_selection(res)["method"] == "hybrid" and load_tau(res) == 0.5
        svc = PolicyLensService(processed=proc, results=res, encode_fn=stub_encode,
                                predict_fn=predict, generate_fn=lambda p: "Section 2(b) prohibits it.")
        info = svc.info()
        assert info["passages"] == len(provs) and info["default_rerank"] is True
        out = svc.ask("Can an official accept a present from a regulated business?", method="bm25")
        assert out["method"] == "bm25" and out["reranked"] and out["sources"][0]["provision_id"] == "SAMPLE1_SEC2_B"
        for m in ("bm25", "dense", "hybrid"):
            assert svc.ask("sworn statement of assets", method=m, rerank=False, generate=False)["sources"]
        try:
            svc.ask("x y z", method="nope")
            assert False
        except ValueError:
            pass