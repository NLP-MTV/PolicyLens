"""Stage 9: formal vs plain-language pairs. For each pair (same group_id, categories 'formal' and
'plain'), compare the rank of the supporting provision and whether both versions reach the top 5.

    python scripts/analyze_wording.py --split test      # or --split all for a descriptive look
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.evaluate import first_relevant_rank
from policylens.metrics import assign_grades
from policylens.pipeline import build_retrievers, load_data
from policylens.schemas import load_questions

MATRIX = [("E1", "bm25", "structure"), ("E2", "dense", "structure"), ("E3", "hybrid", "structure"),
          ("E4", "bm25", "fixed"), ("E5", "dense", "fixed"), ("E6", "hybrid", "fixed")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "val", "test", "all"])
    ap.add_argument("--processed", default=str(config.PROCESSED))
    ap.add_argument("--questions", default=str(config.ANNOT / "questions.jsonl"))
    ap.add_argument("--results", default=str(config.RESULTS))
    a = ap.parse_args()

    qs = [q for q in load_questions(a.questions) if q.answerable and q.relevant
          and (a.split == "all" or q.split == a.split)]
    groups = defaultdict(dict)
    for q in qs:
        if q.category in ("formal", "plain"):
            groups[q.group_id][q.category] = q
    pairs = {g: d for g, d in groups.items() if len(d) == 2}
    if not pairs:
        sys.exit("No formal/plain pairs found (same group_id, categories 'formal' and 'plain').")
    print(f"{len(pairs)} formal/plain pairs")

    by_id, all_chunks = load_data(a.processed)
    rows = []
    for strat, chunks in all_chunks.items():
        retrievers = build_retrievers(chunks, cache_dir=Path(a.processed) / "emb_cache")
        for exp, method, s in MATRIX:
            if s != strat:
                continue
            r = retrievers[method]
            for gid, d in pairs.items():
                ranks = {}
                for cat in ("formal", "plain"):
                    q = d[cat]
                    hits = r.search(q.text, config.DEPTH)
                    grades = assign_grades([chunks[h.idx] for h in hits], q.relevant, by_id)
                    ranks[cat] = first_relevant_rank(grades)
                rows.append({"config": f"{exp}:{method}/{strat}", "group_id": gid,
                             "formal_rank": ranks["formal"], "plain_rank": ranks["plain"]})
    df = pd.DataFrame(rows)
    top = config.TOP_K
    df["formal_in_top5"] = df["formal_rank"].le(top)
    df["plain_in_top5"] = df["plain_rank"].le(top)
    df["both_in_top5"] = df["formal_in_top5"] & df["plain_in_top5"]
    summ = df.groupby("config").agg(
        pairs=("group_id", "count"), formal_top5=("formal_in_top5", "mean"),
        plain_top5=("plain_in_top5", "mean"), both_top5=("both_in_top5", "mean"),
        mean_formal_rank=("formal_rank", "mean"), mean_plain_rank=("plain_rank", "mean")).round(3)
    out = Path(a.results)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{a.split}_wording_pairs.csv", index=False)
    summ.to_csv(out / f"{a.split}_wording_summary.csv")
    pd.set_option("display.width", 200)
    print(summ.to_string())
    print("(ranks are within the top 20; a missing rank means the provision was not retrieved)")


if __name__ == "__main__":
    main()