"""RQ1: formal vs plain-language wording.

For each paraphrase group (one formal + one plain version of the same information need),
compares the rank of the first relevant provision under every configuration.
The rank is recovered from the per-question reciprocal rank saved by run_experiments.py
(RR = 1/rank, 0 = not in top 5), so no retrieval needs to be re-run.

    python scripts/analyze_wording.py --splits val test
Writes results/wording_pairs.csv and results/wording_summary.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.answer_eval import qcat, qgroup, qid
from policylens.schemas import load_questions
from policylens.stats import wilcoxon_paired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--questions", default=str(config.ANNOT / "questions.jsonl"))
    ap.add_argument("--results", default=str(config.RESULTS))
    a = ap.parse_args()
    res = Path(a.results)

    meta = {}
    for q in load_questions(a.questions):
        c = qcat(q).lower()
        kind = "formal" if "formal" in c else "plain" if "plain" in c else None
        if kind and qgroup(q):
            meta[qid(q)] = (qgroup(q), kind)

    frames = [pd.read_csv(res / f"{s}_per_question.csv") for s in a.splits if (res / f"{s}_per_question.csv").exists()]
    if not frames:
        sys.exit("No per-question CSVs found. Run run_experiments.py first.")
    pq = pd.concat(frames, ignore_index=True)
    pq["question_id"] = pq["question_id"].astype(str)
    pq = pq[pq.question_id.isin(meta)].copy()
    pq["group"] = pq.question_id.map(lambda i: meta[i][0])
    pq["kind"] = pq.question_id.map(lambda i: meta[i][1])
    if pq.empty:
        sys.exit("No formal/plain questions with a paraphrase-group ID were found in these splits.")

    rr = pq.pivot_table(index=["config", "group"], columns="kind", values="MRR@5", aggfunc="first").dropna().reset_index()
    rank = lambda x: int(round(1 / x)) if x > 0 else None
    rr["rank_formal"], rr["rank_plain"] = rr["formal"].map(rank), rr["plain"].map(rank)
    rr["hit_formal"], rr["hit_plain"] = rr["formal"] > 0, rr["plain"] > 0
    rr["both_in_top5"] = rr.hit_formal & rr.hit_plain
    rr.rename(columns={"formal": "rr_formal", "plain": "rr_plain"}).to_csv(res / "wording_pairs.csv", index=False)

    rows = []
    for cfg, g in rr.groupby("config"):
        try:
            p = wilcoxon_paired(g["formal"].values, g["plain"].values)
        except Exception:
            p = np.nan
        rows.append({"config": cfg, "n_pairs": len(g),
                     "MRR_formal": round(g.formal.mean(), 4), "MRR_plain": round(g.plain.mean(), 4),
                     "gap(formal-plain)": round(g.formal.mean() - g.plain.mean(), 4),
                     "hit_formal": round(g.hit_formal.mean(), 3), "hit_plain": round(g.hit_plain.mean(), 3),
                     "both_in_top5": round(g.both_in_top5.mean(), 3),
                     "formal_only": int((g.hit_formal & ~g.hit_plain).sum()),
                     "plain_only": int((~g.hit_formal & g.hit_plain).sum()),
                     "wilcoxon_p": p})
    summ = pd.DataFrame(rows)
    summ.to_csv(res / "wording_summary.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(summ.to_string(index=False))
    print(f"\nSaved to {res}/wording_pairs.csv and wording_summary.csv")


if __name__ == "__main__":
    main()