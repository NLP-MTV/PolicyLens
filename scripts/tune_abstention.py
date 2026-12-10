"""Stage 7: choose the abstention threshold tau on the DEVELOPMENT split only.

Scores every dev question (answerable and unanswerable) with the cross-encoder
through the same code path the deployed service uses, then picks the tau that
maximises F1 for "abstain when the top reranked score < tau".

    python scripts/tune_abstention.py
Writes results/abstention.json (read by policylens.service) and results/dev_abstention_scores.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.answer_eval import best_threshold, qanswerable, qcat, qid, qtext
from policylens.schemas import load_questions
from policylens.service import PolicyLensService


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(config.ANNOT / "questions.jsonl"))
    ap.add_argument("--results", default=str(config.RESULTS))
    ap.add_argument("--method", default=None, help="default: method frozen in selection.json")
    ap.add_argument("--min-gain", type=float, default=0.05,
                    help="tau is used only if its F1 beats 'abstain on everything' by at least this much")
    ap.add_argument("--no-threshold", action="store_true", help="force tau=null (prompt-level abstention only)")
    a = ap.parse_args()

    qs = [q for q in load_questions(a.questions) if q.split == "dev"]   # dev ONLY (protocol)
    if not qs:
        sys.exit("No dev questions found.")
    svc = PolicyLensService(results=a.results, generator=None)

    rows = []
    for q in qs:
        rows.append({"question_id": qid(q), "category": qcat(q), "answerable": qanswerable(q),
                     "top_score": svc.top_score(qtext(q), method=a.method), "text": qtext(q)})
    df = pd.DataFrame(rows).dropna(subset=["top_score"])
    n_un = int((~df.answerable).sum())
    print(f"dev questions: {len(df)} ({len(df) - n_un} answerable, {n_un} unanswerable)")
    if n_un == 0 or n_un == len(df):
        print("[warning] dev set needs both answerable and unanswerable questions; tau is not meaningful.")

    best = best_threshold(df.top_score, ~df.answerable)
    # Baseline: abstain on every question (precision = share of unanswerable, recall = 1).
    prev = n_un / len(df)
    baseline_f1 = 2 * prev / (1 + prev) if len(df) else 0.0
    useful = n_un > 0 and best["f1"] >= baseline_f1 + a.min_gain
    if a.no_threshold or not useful:
        why = "forced by --no-threshold" if a.no_threshold else (
            f"F1 {best['f1']:.3f} does not beat the abstain-everything baseline {baseline_f1:.3f} "
            f"by {a.min_gain}")
        print(f"[tau disabled] {why}. The deployed system will rely on prompt-level abstention only.")
        out_tau, note = None, why
    else:
        out_tau, note = best["tau"], "threshold used"
    out = {**best, "tau": out_tau, "candidate_tau": best["tau"], "baseline_f1": baseline_f1,
           "note": note, "chosen_on": "dev", "method": a.method or svc.method, "strategy": svc.strategy,
           "reranker": config.RERANK_MODEL, "n_answerable": len(df) - n_un,
           "n_unanswerable": n_un}
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    (res / "abstention.json").write_text(json.dumps(out, indent=2))
    df.to_csv(res / "dev_abstention_scores.csv", index=False)
    print(json.dumps(out, indent=2))
    print(df.groupby("answerable").top_score.describe().round(3).to_string())


if __name__ == "__main__":
    main()