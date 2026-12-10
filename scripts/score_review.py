"""Stage 9: summarize the filled-in human-review CSV(s) into the answer-quality results.

    python scripts/score_review.py results/review_A.csv results/review_B.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens.answer_eval import reviewer_agreement, summarize_review


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="results/answer_quality_summary.csv")
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in a.files], ignore_index=True)
    if "reviewer" not in df or df["reviewer"].isna().all():
        sys.exit("Fill the 'reviewer' column (e.g. initials) in every row you reviewed.")

    summary = summarize_review(df)
    for col in ("factual_correctness_0_2", "completeness_0_2"):
        summary[f"{col}_weighted_kappa"] = reviewer_agreement(df, col)
    print("=== Answer-quality summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.Series(summary).to_csv(a.out, header=["value"])
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()