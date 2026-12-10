"""Stage 9: score the filled human-review sheet (Table 5 rubric).

Columns each reviewer fills (r1_*, r2_*):
  correctness (0-2), completeness (0-2),
  claims, supported            -> faithfulness = supported / claims
  citations, correct_citations -> citation correctness
Abstention is computed from the system's abstained flag vs. the answerability label.

    python scripts/score_review.py
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.answer_eval import aggregate_reviews


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=str(Path(config.RESULTS) / "answers" / "review_sheet.csv"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    df = pd.read_csv(a.sheet)
    res = aggregate_reviews(df)
    out = Path(a.out or Path(a.sheet).parent / "answer_quality.json")
    out.write_text(json.dumps(res, indent=2))

    f = lambda x: "n/a" if x is None or x != x else f"{x:.3f}"
    print(f"rows: {res['n_rows']}   answered answerable: {res['n_answered_answerable']}\n")
    for c in ("correctness", "completeness"):
        e = res[c]
        print(f"{c:<22} mean={f(e['mean'])} (0-2)  n={e['n']}  "
              f"exact agreement={f(e.get('exact_agreement'))}  weighted kappa={f(e.get('weighted_kappa'))}")
    for c in ("faithfulness", "citation_correctness"):
        e = res[c]
        print(f"{c:<22} pooled={f(e.get('pooled'))}  per-answer mean={f(e.get('per_answer_mean'))}  n={e['n']}")
    print("abstention:", json.dumps(res["abstention"], indent=2))
    # answers that mention a section number that was never retrieved are worth a manual look
    if "auto_unverified_sections" in df:
        n = df.auto_unverified_sections.fillna("").astype(str).str.len().gt(0).sum()
        print(f"\nanswers citing a section not in the retrieved context: {n}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()