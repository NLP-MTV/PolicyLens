"""Stages 4-6 + 9: run E1-E7 on one split and save per-question results, summaries, and tests.

Workflow (protocol from the proposal):
  1. python scripts/tune.py                           # dev split only, then edit config.py
  2. python scripts/run_experiments.py --split val    # compare configs, writes results/selection.json
  3. python scripts/run_experiments.py --split test   # final, frozen; uses results/selection.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.evaluate import METRICS, evaluate, summarize
from policylens.pipeline import build_retrievers, load_data
from policylens.retrievers import CrossEncoderReranker
from policylens.schemas import load_questions
from policylens.stats import holm, wilcoxon_paired

MATRIX = [("E1", "bm25", "structure"), ("E2", "dense", "structure"), ("E3", "hybrid", "structure"),
          ("E4", "bm25", "fixed"), ("E5", "dense", "fixed"), ("E6", "hybrid", "fixed")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "val", "test"])
    ap.add_argument("--processed", default=str(config.PROCESSED))
    ap.add_argument("--questions", default=str(config.ANNOT / "questions.jsonl"))
    ap.add_argument("--results", default=str(config.RESULTS))
    ap.add_argument("--bge", action="store_true", help="also run supplementary S1 (BGE dense)")
    a = ap.parse_args()
    res_dir = Path(a.results)
    res_dir.mkdir(parents=True, exist_ok=True)

    questions = [q for q in load_questions(a.questions) if q.split == a.split]
    if not questions:
        sys.exit(f"No questions in split '{a.split}'. Run scripts/make_splits.py.")
    by_id, all_chunks = load_data(a.processed)
    print(f"split={a.split}: {len(questions)} questions")

    cache = Path(a.processed) / "emb_cache"
    retrievers = {s: build_retrievers(all_chunks[s], cache_dir=cache) for s in all_chunks}

    frames = []
    for exp, method, strat in MATRIX:
        if strat not in retrievers:
            print(f"[skip] {exp}: no {strat} chunks")
            continue
        r = retrievers[strat][method]
        df = evaluate(f"{exp}:{method}/{strat}", lambda q, r=r: r.search(q, config.DEPTH),
                      all_chunks[strat], questions, by_id)
        frames.append(df)
    per_q = pd.concat(frames, ignore_index=True)

    # ---- choose the best E1-E6 configuration (MRR@5, tie-break R@5), freezing it on val
    sel_path = res_dir / "selection.json"
    means = per_q.groupby("config")[["MRR@5", "R@5"]].mean()
    if a.split == "val" or not sel_path.exists():
        if a.split == "test":
            print("[warning] no selection.json: selecting on TEST data is not allowed by the protocol")
        best_cfg = means.sort_values(["MRR@5", "R@5"], ascending=False).index[0]
        sel_path.write_text(json.dumps({"config": best_cfg, "chosen_on": a.split}, indent=2))
    best_cfg = json.loads(sel_path.read_text())["config"]
    exp_id, rest = best_cfg.split(":")
    method, strat = rest.split("/")
    print(f"selected configuration: {best_cfg}")

    # ---- E7: reranking on the selected configuration (same candidate depth)
    reranker = CrossEncoderReranker(all_chunks[strat])
    base = retrievers[strat][method]
    e7 = evaluate(f"E7:{method}/{strat}+rerank", lambda q: base.search(q, config.DEPTH),
                  all_chunks[strat], questions, by_id, reranker=reranker)
    per_q = pd.concat([per_q, e7], ignore_index=True)

    # ---- optional S1: BGE as an alternative dense retriever
    if a.bge:
        from policylens.retrievers import DenseRetriever
        bge = DenseRetriever(all_chunks[strat], model_name=config.BGE_MODEL, cache_dir=cache)
        df = evaluate(f"S1:bge/{strat}", lambda q: bge.search(q, config.DEPTH),
                      all_chunks[strat], questions, by_id)
        per_q = pd.concat([per_q, df], ignore_index=True)

    # ---- rule for deploying the reranker, fixed in advance and applied on the VALIDATION split only:
    #      adopt if mean MRR@5 improves and mean nDCG@5 does not decrease versus the selected base config
    if a.split == "val":
        m = per_q.groupby("config")[["MRR@5", "nDCG@5"]].mean()
        e7 = next(c for c in m.index if c.startswith("E7"))
        adopted = bool(m.loc[e7, "MRR@5"] > m.loc[best_cfg, "MRR@5"]
                       and m.loc[e7, "nDCG@5"] >= m.loc[best_cfg, "nDCG@5"])
        sel = json.loads(sel_path.read_text())
        sel.update(rerank_adopted=adopted,
                   rerank_rule="mean MRR@5 up and mean nDCG@5 not down on validation")
        sel_path.write_text(json.dumps(sel, indent=2))
        print(f"reranking adopted for deployment: {adopted}")

    # ---- outputs
    per_q.to_csv(res_dir / f"{a.split}_per_question.csv", index=False)
    summary = summarize(per_q)
    summary.to_csv(res_dir / f"{a.split}_summary.csv", index=False)
    by_cat = per_q.groupby(["config", "category"])[METRICS].mean().round(3)
    by_cat.to_csv(res_dir / f"{a.split}_by_category.csv")

    # ---- paired Wilcoxon tests (Holm-corrected) on the comparisons that answer RQ1-RQ3
    wide = {m: per_q.pivot(index="question_id", columns="config", values=m) for m in ("MRR@5", "nDCG@5")}
    names = list(wide["MRR@5"].columns)
    find = lambda prefix: next((n for n in names if n.startswith(prefix)), None)
    pairs = [(find("E3"), find("E1")), (find("E3"), find("E2")), (find("E2"), find("E1")),
             (find("E1"), find("E4")), (find("E2"), find("E5")), (find("E3"), find("E6")),
             (find("E7"), best_cfg)]
    rows = []
    for m in wide:
        for x, y in pairs:
            if x and y and x in wide[m] and y in wide[m]:
                rows.append({"metric": m, "A": x, "B": y,
                             "mean_diff(A-B)": round((wide[m][x] - wide[m][y]).mean(), 4),
                             "p": wilcoxon_paired(wide[m][x].values, wide[m][y].values)})
    tests = pd.DataFrame(rows)
    if len(tests):
        tests["p_holm"] = holm(tests["p"].tolist())
        tests.to_csv(res_dir / f"{a.split}_significance.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\n=== Summary (mean, 95% bootstrap CI) ===")
    print(summary.to_string(index=False))
    if len(tests):
        print("\n=== Paired Wilcoxon (Holm-adjusted) ===")
        print(tests.round(4).to_string(index=False))
    print(f"\nSaved to {res_dir}/")


if __name__ == "__main__":
    main()