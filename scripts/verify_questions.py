"""Check draft questions against YOUR extracted corpus and prepare questions.jsonl.

For every draft question this script:
  * resolves each candidate provision_id against data/processed/provisions.jsonl
    (exact match, or a unique match on the same document + section/subsection, e.g. a
    constitutional "CONST1987_ART11_SEC1" resolves to "CONST1987_ART11_ARTXI_SEC1");
  * fills the supporting span with the provision text when the draft left it empty;
  * writes fully matched questions to questions.jsonl and the rest to questions_needs_review.jsonl;
  * writes questions_review.csv showing each question beside the provision text it was matched to,
    plus BM25 suggestions for unmatched / unannotated / unanswerable questions.

A human MUST read questions_review.csv: a matching ID does not prove the provision answers the question.

    python scripts/verify_questions.py
    python scripts/verify_questions.py --draft my_draft.jsonl --out data/annotations/questions.jsonl --force
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.chunking import structure_chunks
from policylens.retrievers import BM25Retriever
from policylens.schemas import Relevance, load_provisions, load_questions, write_jsonl

SPAN_CAP = 3000
AUTO_NOTE = "auto-matched: confirm in questions_review.csv"


def resolve(pid, by_id, doc_ids):
    """Return (resolved_id or None, status)."""
    if pid in by_id:
        return pid, "OK"
    doc = max((d for d in doc_ids if pid.startswith(d + "_")), key=len, default=None)
    if doc is None:
        return None, "MISSING (document not in corpus)"
    suffix = pid[len(doc) + 1:]
    cands = [p for p in by_id if by_id[p].document_id == doc and (p == f"{doc}_{suffix}" or p.endswith("_" + suffix))]
    if len(cands) == 1:
        return cands[0], f"RESOLVED (was {pid})"
    if len(cands) > 1:
        return None, f"AMBIGUOUS: {', '.join(sorted(cands)[:4])}"
    return None, "MISSING (no such section in extracted text)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default=str(config.ANNOT / "questions_draft.jsonl"))
    ap.add_argument("--provisions", default=str(config.PROCESSED / "provisions.jsonl"))
    ap.add_argument("--out", default=str(config.ANNOT / "questions.jsonl"))
    ap.add_argument("--review", default=str(config.ANNOT / "questions_review.csv"))
    ap.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists() and out.stat().st_size > 0 and not a.force:
        sys.exit(f"{out} already exists (it may contain your own annotations). "
                 f"Use --out <other file> or --force.")

    provs = load_provisions(a.provisions)
    by_id = {p.provision_id: p for p in provs}
    doc_ids = {p.document_id for p in provs}
    chunks = structure_chunks(provs)
    bm25 = BM25Retriever(chunks)

    def suggestions(text, n=3):
        hits = bm25.search(text, n)
        return " || ".join(f"{chunks[h.idx].chunk_id}: {' '.join(chunks[h.idx].text.split())[:90]}" for h in hits)

    ready, review_q, rows = [], [], []
    for q in load_questions(a.draft):
        ok = True
        resolved = []
        if q.answerable and not q.relevant:
            ok = False
            rows.append(dict(question_id=q.question_id, group_id=q.group_id, category=q.category,
                             question=q.text, provision_id="", grade="", status="NO CANDIDATE: annotate",
                             heading="", provision_text_start="", suggestions=suggestions(q.text)))
        for r in q.relevant:
            pid, status = resolve(r.provision_id, by_id, doc_ids)
            if pid is None:
                ok = False
                rows.append(dict(question_id=q.question_id, group_id=q.group_id, category=q.category,
                                 question=q.text, provision_id=r.provision_id, grade=r.grade, status=status,
                                 heading="", provision_text_start="", suggestions=suggestions(q.text)))
                resolved.append(r)
                continue
            p = by_id[pid]
            span = r.span or p.text[:SPAN_CAP]
            resolved.append(Relevance(pid, r.grade, span))
            rows.append(dict(question_id=q.question_id, group_id=q.group_id, category=q.category,
                             question=q.text, provision_id=pid, grade=r.grade, status=status,
                             heading=p.heading, provision_text_start=" ".join(p.text.split())[:300],
                             suggestions=""))
        if not q.answerable:        # show nearest passages so a human can confirm nothing answers it
            rows.append(dict(question_id=q.question_id, group_id=q.group_id, category=q.category,
                             question=q.text, provision_id="", grade="", status="UNANSWERABLE: confirm",
                             heading="", provision_text_start="", suggestions=suggestions(q.text)))
        q.relevant = resolved
        if ok:
            if q.answerable:
                q.notes = f"{q.notes}; {AUTO_NOTE}" if q.notes else AUTO_NOTE
            ready.append(q)
        else:
            review_q.append(q)

    write_jsonl(out, ready)
    nr_path = out.with_name(out.stem + "_needs_review.jsonl")
    write_jsonl(nr_path, review_q)
    fields = ["question_id", "group_id", "category", "question", "provision_id", "grade", "status",
              "heading", "provision_text_start", "suggestions"]
    with open(a.review, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"{len(ready)} questions ready -> {out}")
    print(f"{len(review_q)} need review -> {nr_path}")
    print(f"review sheet -> {a.review}")
    print("Next: read the review sheet, fix IDs in the draft (or annotate the TODOs), rerun with --force,\n"
          "then run scripts/make_splits.py.")


if __name__ == "__main__":
    main()