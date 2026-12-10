"""Stage 9: generate answers for a stratified review sample and write the review sheet.

Samples ~20 answerable + ~10 unanswerable questions from val + test (seeded, spread
across categories), runs the full RAG pipeline, and writes:
  results/answers/answers.jsonl       full outputs (answer, passages, timings)
  results/answers/review_sheet.csv    one row per question, blank columns for two reviewers
  results/answers/run_meta.json       model, prompt version, tau, seed, hardware

    python scripts/generate_answers.py                # needs Ollama running with the model pulled
    python scripts/generate_answers.py --retrieval-only
"""
import argparse
import json
import platform
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.answer_eval import qanswerable, qcat, qid, qtext
from policylens.rag import PROMPT_VERSION
from policylens.schemas import load_questions
from policylens.service import PolicyLensService

REVIEW_COLS = ["correctness", "completeness", "claims", "supported", "citations", "correct_citations"]


def stratified(qs, n, rng):
    """Round-robin over categories so every category is represented."""
    groups = defaultdict(list)
    for q in qs:
        groups[qcat(q)].append(q)
    for g in groups.values():
        rng.shuffle(g)
    out, keys = [], sorted(groups)
    while len(out) < n and any(groups.values()):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(config.ANNOT / "questions.jsonl"))
    ap.add_argument("--results", default=str(config.RESULTS))
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--n-answerable", type=int, default=20)
    ap.add_argument("--n-unanswerable", type=int, default=10)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--method", default=None)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--retrieval-only", action="store_true")
    a = ap.parse_args()

    pool = [q for q in load_questions(a.questions) if q.split in a.splits]
    rng = random.Random(a.seed)
    sample = (stratified([q for q in pool if qanswerable(q)], a.n_answerable, rng) +
              stratified([q for q in pool if not qanswerable(q)], a.n_unanswerable, rng))
    if not sample:
        sys.exit("No questions in the requested splits.")
    print(f"sampled {len(sample)} questions from {a.splits}")

    svc = PolicyLensService(results=a.results)
    if not a.retrieval_only and not svc.generator.available():
        print(f"[warning] Ollama model '{svc.generator.model}' not reachable; answers will be empty. "
              f"Start Ollama and `ollama pull {svc.generator.model}`.")

    out_dir = Path(a.results) / "answers"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out_dir / "answers.jsonl", "w", encoding="utf-8") as f:
        for i, q in enumerate(sample, 1):
            r = svc.ask(qtext(q), method=a.method, rerank=False if a.no_rerank else None,
                        generate=not a.retrieval_only)
            r.update(question_id=qid(q), category=qcat(q), answerable=qanswerable(q))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(sample)}] {qid(q)} abstained={r['abstained']} {r['timings']['total_ms']:.0f} ms")
            row = {"question_id": qid(q), "split": q.split, "category": qcat(q),
                   "answerable": qanswerable(q), "question": qtext(q), "answer": r["answer"],
                   "abstained": r["abstained"], "abstain_reason": r["abstain_reason"],
                   "auto_cited_ranks": ",".join(map(str, r["cited"])),
                   "auto_unverified_sections": ",".join(r["unverified_sections"]),
                   "retrieved": " | ".join(f"[{p['rank']}] {p['citation']}" for p in r["passages"]),
                   "total_ms": r["timings"]["total_ms"], "generation_error": r["generation_error"]}
            for rv in ("r1", "r2"):
                row.update({f"{rv}_{c}": "" for c in REVIEW_COLS})
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "review_sheet.csv", index=False)
    (out_dir / "run_meta.json").write_text(json.dumps({
        "model": svc.generator.model, "prompt_version": PROMPT_VERSION, "tau": svc.tau,
        "retrieval": {"method": a.method or svc.method, "strategy": svc.strategy,
                      "rerank": not a.no_rerank and svc.rerank_default},
        "seed": a.seed, "splits": a.splits, "platform": platform.platform(),
        "processor": platform.processor(), "python": platform.python_version()}, indent=2))
    print(f"Saved to {out_dir}/  - now fill the r1_*/r2_* columns (Table 5 rubric), then run score_review.py")


if __name__ == "__main__":
    main()