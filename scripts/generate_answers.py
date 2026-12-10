"""Stage 7/9: run PolicyLens on a stratified sample and prepare the human-review sheet.

    python scripts/generate_answers.py                 # needs Ollama running with the model pulled
    python scripts/generate_answers.py --stub-llm      # no LLM: tests the plumbing only

Outputs (results/): answers_for_review.csv (fill the rubric columns), answers_full.jsonl.
Sample: ~20 answerable + ~10 unanswerable questions from the val and test splits (config.REVIEW_SAMPLE).
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.answer_eval import RUBRIC_COLS
from policylens.schemas import load_questions
from policylens.service import PolicyLensService


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--processed", default=str(config.PROCESSED))
    ap.add_argument("--questions", default=str(config.ANNOT / "questions.jsonl"))
    ap.add_argument("--results", default=str(config.RESULTS))
    ap.add_argument("--method", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--stub-llm", action="store_true")
    a = ap.parse_args()

    gen = (lambda prompt: "[stub answer] See the cited provisions.") if a.stub_llm else None
    svc = PolicyLensService(processed=a.processed, results=a.results, method=a.method,
                            rerank=a.rerank, generate_fn=gen)
    print(f"config: method={a.method or svc.default_method}, strategy={svc.strategy}, "
          f"rerank={svc.default_rerank if a.rerank is None else a.rerank}, tau={svc.tau}")

    qs = [q for q in load_questions(a.questions) if q.split in a.splits]
    rng = random.Random(config.SEED)
    ans = [q for q in qs if q.answerable and q.relevant]
    una = [q for q in qs if not q.answerable]
    sample = (rng.sample(ans, min(len(ans), config.REVIEW_SAMPLE["answerable"])) +
              rng.sample(una, min(len(una), config.REVIEW_SAMPLE["unanswerable"])))
    print(f"reviewing {len(sample)} questions ({len(ans)} answerable / {len(una)} unanswerable available)")

    out_dir = Path(a.results)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, full = [], []
    for i, q in enumerate(sample, 1):
        r = svc.ask(q.text, method=a.method, rerank=a.rerank, generate=True)
        print(f"[{i}/{len(sample)}] {q.question_id}: "
              f"{'ABSTAINED' if r['abstained'] else (r['error'] or 'answered')}")
        evidence = "\n\n".join(f"[{s['rank']}] {s['label']}: {' '.join(s['text'].split())[:600]}"
                               for s in r["sources"])
        row = {"question_id": q.question_id, "category": q.category, "split": q.split,
               "question": q.text, "answerable": q.answerable,
               "reference_provisions": ";".join(x.provision_id for x in q.relevant if x.grade == 2),
               "answer": r["answer"] or "", "abstained": r["abstained"],
               "abstain_reason": r["abstain_reason"] or "", "error": r["error"] or "",
               "unsupported_citations": ";".join(r["unsupported_citations"]),
               "retrieved": ";".join(s["provision_id"] or s["chunk_id"] for s in r["sources"]),
               "evidence": evidence, **r["timings_ms"]}
        row.update({c: "" for c in RUBRIC_COLS})
        rows.append(row)
        full.append({"question_id": q.question_id, **r})

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / "answers_for_review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "answers_full.jsonl", "w", encoding="utf-8") as f:
        for r in full:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {out_dir / 'answers_for_review.csv'}. Two reviewers should each fill the rubric "
          "columns (copy the file; set the 'reviewer' column), checking every claim against 'evidence'.")


if __name__ == "__main__":
    main()