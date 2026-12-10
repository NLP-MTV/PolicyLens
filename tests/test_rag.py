"""Unit tests for Stages 7-9 logic. No models are downloaded and no server is needed.
    pytest tests/test_rag.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import rag
from policylens.answer_eval import aggregate_reviews, best_threshold, qanswerable, weighted_kappa
from policylens.service import dedupe, hits_to_passages


def P(rank, title="Republic Act No. 6713", section="Section 7", sub="7(d)", text="gift text", **kw):
    return rag.Passage(rank=rank, document_id="RA" + title.split()[-1], document_title=title, section=section,
                       subsection=sub, heading="Solicitation or acceptance of gifts", text=text, **kw)


class FakeGen:
    model = "fake"
    def __init__(self, reply): self.reply = reply
    def generate(self, prompt): return self.reply


def test_prompt_contains_question_context_and_rules():
    pr = rag.build_prompt("Can I accept a gift?", [P(1)])
    assert "Can I accept a gift?" in pr and "[1] Document: Republic Act No. 6713" in pr
    assert "ONLY the supplied policy provisions" in pr and pr.rstrip().endswith("Answer:")


def test_section_label_and_citation():
    assert P(1).section_label == "Section 7(d)"
    assert P(1).citation == "Republic Act No. 6713, Section 7(d)"


def test_cited_ranks_by_name_and_marker():
    ps = [P(1), P(2, title="Republic Act No. 3019", section="Section 3", sub="3(b)")]
    assert rag.cited_ranks("Under RA 6713, Section 7(d), gifts are barred.", ps) == [1]
    assert rag.cited_ranks("See [2].", ps) == [2]
    assert rag.cited_ranks("Gifts are bad.", ps) == []


def test_unverified_sections_flags_invented_section():
    ps = [P(1)]
    assert rag.unverified_sections("Section 7(d) applies; so does Section 99.", ps) == ["99"]
    assert rag.unverified_sections("Section 7 applies.", ps) == []


def test_threshold_abstention_skips_llm():
    class Boom:
        def generate(self, _): raise AssertionError("LLM must not be called")
    p = P(1, rerank_score=0.05)
    r = rag.answer_from_passages("q", [p], Boom(), tau=0.3, rerank_used=True)
    assert r["abstained"] and r["abstain_reason"] == "threshold"


def test_model_abstention_and_normal_answer():
    ps = [P(1, rerank_score=0.9)]
    r = rag.answer_from_passages("q", ps, FakeGen("The available corpus does not contain enough evidence."), 0.3, True)
    assert r["abstained"] and r["abstain_reason"] == "model"
    r = rag.answer_from_passages("q", ps, FakeGen("Gifts are prohibited (Republic Act No. 6713, Section 7(d))."), 0.3, True)
    assert not r["abstained"] and r["cited"] == [1]


def test_no_passages_abstains():
    assert rag.answer_from_passages("q", [], None)["abstain_reason"] == "no_evidence"


def test_generation_error_is_reported_not_raised():
    class Down:
        model = "x"
        def generate(self, _): raise rag.GenerationError("offline")
    r = rag.answer_from_passages("q", [P(1)], Down())
    assert r["generation_error"] == "offline" and not r["abstained"]


def test_hits_to_passages_accepts_index_tuples_and_objects():
    chunks = [{"chunk_id": "c0", "provision_id": "A", "text": "a"}, SimpleNamespace(chunk_id="c1", provision_id="B", text="b")]
    ps = hits_to_passages([(1, 0.5), (0, 0.2)], chunks)
    assert [p.chunk_id for p in ps] == ["c1", "c0"] and ps[0].score == 0.5
    assert [p.chunk_id for p in hits_to_passages([chunks[1]], chunks)] == ["c1"]


def test_dedupe_keeps_first_per_provision_and_reranks_positions():
    ps = [P(1, provision_id="A"), P(2, provision_id="A"), P(3, provision_id="B")]
    out = dedupe(ps)
    assert [p.provision_id for p in out] == ["A", "B"] and [p.rank for p in out] == [1, 2]


def test_best_threshold_separates_classes():
    r = best_threshold([0.9, 0.8, 0.1, 0.2], [False, False, True, True])
    assert r["f1"] == 1.0 and 0.2 < r["tau"] < 0.8


def test_qanswerable_variants():
    assert qanswerable({"answerable": "unanswerable"}) is False
    assert qanswerable({"category": "Unanswerable"}) is False
    assert qanswerable({"answerable": True}) is True


def test_weighted_kappa_perfect_and_disagreement():
    assert weighted_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    assert weighted_kappa([0, 1, 2, 0], [2, 1, 0, 2]) < 0.5


def test_aggregate_reviews():
    df = pd.DataFrame({
        "answerable": [True, True, False, False], "abstained": [False, False, True, False],
        "r1_correctness": [2, 1, np.nan, np.nan], "r2_correctness": [2, 1, np.nan, np.nan],
        "r1_completeness": [2, 0, np.nan, np.nan], "r2_completeness": [1, 0, np.nan, np.nan],
        "r1_claims": [4, 2, 0, 0], "r2_claims": [4, 2, 0, 0],
        "r1_supported": [4, 1, 0, 0], "r2_supported": [3, 1, 0, 0],
        "r1_citations": [2, 2, 0, 0], "r2_citations": [2, 2, 0, 0],
        "r1_correct_citations": [2, 1, 0, 0], "r2_correct_citations": [2, 1, 0, 0]})
    out = aggregate_reviews(df)
    assert out["n_answered_answerable"] == 2
    assert out["correctness"]["mean"] == 1.5 and out["correctness"]["exact_agreement"] == 1.0
    assert abs(out["faithfulness"]["pooled"] - 0.75) < 1e-9
    a = out["abstention"]
    assert a["correct_abstentions"] == 1 and a["missed_abstentions_(answered_unanswerable)"] == 1


def test_model_abstained_catches_common_phrasings():
    assert rag.model_abstained("The provided policy provisions do not contain any information regarding X.")
    assert rag.model_abstained("Based on the corpus, it is not possible to determine whether a court can stop it.")
    assert not rag.model_abstained("Section 7(d) prohibits gifts " + "in detail " * 25 + ". Section 3 does not contain exceptions.")


def test_dedupe_does_not_collapse_passages_without_ids():
    ps = [P(1, text="a"), P(2, text="b"), P(3, text="c")]
    for p in ps:
        p.provision_id = p.chunk_id = ""
    assert len(dedupe(ps)) == 3


def test_chunk_to_passage_handles_unusual_field_names_and_dataclasses():
    import dataclasses
    from policylens.service import chunk_to_passage

    @dataclasses.dataclass
    class C:
        uid: str
        doc_title: str
        chunk_text: str
        section_label: str = "Section 7"

    p = chunk_to_passage(C("c1", "Republic Act No. 6713", "Public officials shall not accept gifts."), 1)
    assert p.chunk_id == "c1" and p.document_title == "Republic Act No. 6713"
    assert p.text.startswith("Public officials") and p.section_label == "Section 7"


def test_chunk_to_passage_fails_loudly_when_text_is_missing():
    import pytest
    from policylens.service import chunk_to_passage
    with pytest.raises(ValueError, match="Fields seen"):
        chunk_to_passage({"foo": 1}, 1)


def test_hit_objects_and_label_based_chunks():
    import dataclasses
    from policylens.service import derive_section, derive_title, hits_to_passages

    @dataclasses.dataclass
    class Chunk:
        chunk_id: str
        document_id: str
        text: str
        label: str
        provision_id: object = None

    @dataclasses.dataclass
    class Hit:
        idx: int
        score: float

    chunks = [Chunk("a", "RA6713", "Public officials shall not accept gifts.",
                    "Republic Act No. 6713 (Code of Conduct), Section 7(d)", "RA6713_SEC7_D"),
              Chunk("b@0", "RA3019", "fixed text", "Republic Act No. 3019 (chunk 0)")]
    ps = hits_to_passages([Hit(0, 1.5), Hit(1, 0.2)], chunks)
    assert ps[0].section_label == "Section 7(d)"
    assert ps[0].document_title == "Republic Act No. 6713 (Code of Conduct)"
    assert ps[0].citation.endswith("Section 7(d)") and ps[0].score == 1.5
    assert ps[1].document_title == "Republic Act No. 3019" and ps[1].section_label == ""
    assert derive_section("", "RA6713_SEC7_D") == "7(d)"
    assert derive_section("", "CONST1987_ART11_ARTXI_SEC1") == "1"
    assert derive_title("1987 Constitution, Article XI (X), Section 1") == "1987 Constitution, Article XI (X)"
    assert rag.cited_ranks("Under RA 6713, Section 7(d), gifts are barred.", ps) == [1]